# B — basalt converter and `.basalt` pack: study notes for a `minicpmo` converter

Repo root: `basalt-omni` (paths below are relative to it). Read-only study; nothing in the repo was edited.
Line numbers are from the tree as checked out on 2026-12-17.

How things were verified
- Read in full: `docs/model-file.md`, `docs/model-file/gemma4.md`, `docs/basalt-file-changelog.md`, `docs/release-manifest.md`,
  `docs/architecture/adding-a-model.md`, `docs/model-file/qwen38-27b.md`, `include/basalt/core/model_format.hpp`,
  `tools/model_file.py`, `tools/convert/{convert,convert_job,checkpoint,checkpoint_file,checkpoint_tensors,checkpoint_gemma4,
  checkpoint_qwen35,fp8_fp4_codecs,fp4q_cuda,nvfp4_gptq_cuda,pack_vision,glm5next_tiny_pack}.py`, `tools/convert/arch/*.py`,
  `tools/convert/test_checkpoint_gemma4.py`. Read in the relevant parts: `convert_sources.py` (1-330), `model_sections.py`,
  `quant_codecs.py`, `checkpoint_experts.py`, `tools/tokenizer.py`, `tools/gguf_writer.py`, `tools/gguf_reader.py`,
  `src/core/model_file.cpp`, `src/models/gemma4/{pack.cpp,meta.hpp,adapter.cpp,model.cpp}`, `src/vision/mmproj.cpp`,
  `serve/engine/modelfile.py`, `serve/server.py`, `serve/models/__init__.py`.
- Ran (macOS arm64, no CUDA, no torch in the venv, Python 3.13.15 from the repo's `.venv`):
  the whole converter suite, 529 tests OK, 7 skipped, 83 s; see section 6.
- Built the tiny glm5next pack and dumped its header: one-file pack, header version 2 (section 1).
- A sibling's reference clone of the MiniCPM-o 4.5 HF repo exists at
  `/private/tmp/claude-501/s/245218699731/scratchpad/minicpmo-ref` (git-LFS pointers: no weights, no real `tokenizer.json`).
  I read its `config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `README.md` front matter. Facts from it
  are in section 9 and are marked "ref clone".

---------------------------------------------------------------------------------------------------------------------------

## 1. The `.basalt` container

Authoritative layout: `include/basalt/core/model_format.hpp:1-86`. Python side: `tools/model_file.py`. C++ reader:
`src/core/model_file.cpp:319-412` (`ModelFile::open`).

### 1.1 Bytes (little-endian)

```
[0, 64 KiB)     FileHeader (64 B) + n_sections x SectionEntry (128 B) [+ extra_parts x PartEntry (40 B), part 1 only]; rest zero
every section   starts at a multiple of 2 MiB (kSectionAlign); bytes between sections are zero
file end        = end of the last section's data (no trailing pad); header.file_bytes says exactly this
```

Constants (`model_format.hpp:47-52`, `model_file.py:27-39`):

| name | value |
|---|---|
| magic | `BASALTMF` (8 bytes) |
| header bytes | 64 KiB = 65536 |
| section align | 2 MiB = 2097152 |
| tensor align inside `gguf` | 4096 |
| max sections | (65536 - 64) / 128 = 511 |
| max parts | 99 |

`FileHeader` (`model_format.hpp:54-64`), Python `struct "<8sIIQBB6s32s"` (`model_file.py:34`):

| off | size | field |
|---|---|---|
| 0 | 8 | magic `BASALTMF` |
| 8 | 4 | version u32 (2 or 3) |
| 12 | 4 | n_sections u32 |
| 16 | 8 | file_bytes u64 (this file's size; truncation check) |
| 24 | 1 | part (0 for part 1 / one-file pack) |
| 25 | 1 | extra_parts (0 for a one-file pack) |
| 26 | 6 | reserved, zero |
| 32 | 32 | pack_id (SHA-256 of the section table; all zero for a one-file pack) |

`SectionEntry` (`model_format.hpp:66-74`), Python `"<64sQQ32sB15s"` (`model_file.py:35`):

| off | size | field |
|---|---|---|
| 0 | 64 | name, NUL-padded UTF-8 (writer refuses >= 64 bytes, so at most 63) |
| 64 | 8 | offset u64 from the start of that part's file, multiple of 2 MiB, >= 64 KiB |
| 72 | 8 | bytes u64 |
| 80 | 32 | SHA-256 of the section's bytes |
| 112 | 1 | part that holds it (0 in a one-file pack) |
| 113 | 15 | reserved, zero |

`PartEntry` (part 1 only, after the section table): `u64 bytes; u8 pack_id[32]` (`model_format.hpp:77-81`, `model_file.py:36`).
`pack_id` = SHA-256 over `name + "\0" + pack("<BQQ", part, off, size) + sha256` of each table row (`model_file.py:61-66`).

### 1.2 Version fields (there are several; do not confuse them)

- Header `version` u32: the Python writer writes **2 for a one-file pack and 3 only for a pack in parts**:
  `model_file.py:76` `(VERSION if extra_parts else LEGACY_VERSION)`. Verified on a freshly built pack: header unpacks to
  `(b'BASALTMF', 2, 11, 29373970, 0, 0)`. Test pins it: `tools/convert/test_parts.py:105` "one file: version 2 (#2872)".
  The engine reads 2 and 3 (`src/core/model_file.cpp:337`), refuses version 2 with parts (`:344`).
  NOTE a documentation conflict: `model_format.hpp:15` and `docs/basalt-file-changelog.md:8` say every pack is written as
  version 3; `docs/model-file.md:9` and the code say one file = version 2. The code wins. C++ test writers use
  `kModelVersion` = 3 for one file (`src/models/ernie55/pack_test.cpp:77-78`), which also reads.
- `meta.format` = `"basalt"`, `meta.version` = `2`: constants every converter writes (`checkpoint_gemma4.py:895`,
  `convert.py:482`). I found no reader of either in `src/`, `serve/` or `tools/` (only the v1->v2 migration sets it).
- Text sub-formats: `dense.index` first line `# dense index v3` (`model_sections.py:339-347`, `Dense.index_text`);
  `experts.layout` `# experts v5|v6|v7|v8` (`checkpoint_gemma4.py:402`, `model_sections.py:418`).
- `vision/mmproj` is GGUF v3. `gguf_kv["general.quantization_version"] = 2`, `general.file_type = 40` are just metadata
  (`checkpoint_gemma4.py:701-702`).

### 1.3 Writer API (`tools/model_file.py`)

- `ModelWriter(path, exclusive=False)` `:82-96` writes 64 KiB of zeros, then sections in call order.
  - `_start(name)` `:98-107`: refuses a name of >= 64 bytes, a duplicate name, more than 511 sections; pads to 2 MiB.
  - `add_bytes(name, data)` `:109`, `add_file(name, src, offset=0, size=None)` `:119`, `add_chunks(name, iterator)` `:138`,
    `add_parts(name, parts, align=4096) -> offsets` `:151-191` (one section of several zero-padded aligned parts; a part
    is `bytes`, a `Stream(size, chunks)` `:47-51`, or `(src_path, offset, size)`; the returned offsets are relative to the
    section start and become `meta.tensors[name].offset`).
  - `close()` `:193-197` seeks to 0 and writes `build_header(0, 0, zeros, end, entries)` `:69-79`.
  - `ModelWriter.section_limit` (class attribute) `:86`, `_check` `:115-117`: a section larger than one part may hold is an
    error; `convert.py:692` sets it from `--max-part-gb` (default 480 GB).
- `append_section(path, name, src, new_meta, undo_dir)` `:212-283` and `undo_append` `:286-323`: add one section to an
  existing one-file pack without moving any other (new section + new meta past the end, one header rewrite).
- Parts: `plan_parts` `:450`, `PartPlan` `:482`, `resplit` `:518`, `split_in_place` `:607`; `glue_names` `:435-441` keeps
  `gguf` and every section named by a `meta.tensors[*].section` in one part.
- Staging used by every converter: `model_sections.stage_pack(out)` `model_sections.py:40-49` (a `.NAME.<uuid>.partial`
  file opened exclusive) and `publish_pack(partial, out, force)` `:52-64` (atomic rename/link).

### 1.4 Reader API

- Python `ModelFile(path, versions=(2, 3), one_file=False)` `model_file.py:331-420`: `.sections[name] = (offset, bytes,
  sha256)`, `.names()`, `.section(name)`, `.at(name)`, `.read(name)`, `.verify(name)`; `verify_all(path)` `:716`.
  It accepts any section name.
- C++ `core::ModelFile` (`include/basalt/core/model_file.hpp:82-123`): `open` `src/core/model_file.cpp:319-412`,
  `find` `:414`, `range` `:420-425` (a zero-byte section reads as absent), `read` `:427`, `load_meta` `:435-443`,
  `register_gguf_view` `:471-531`, `model_sources` `:535-549`.
  `open` checks only magic, version, part fields, table size, truncation, and per section: offset multiple of 2 MiB,
  `>= 64 KiB`, inside the file (`:405`). It does not look at names and does not verify SHA-256.

### 1.5 The `meta` section (JSON)

One UTF-8 JSON object, written last by convention, compact:
`json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")` (`checkpoint_gemma4.py:921`).
Non-finite floats must be made strings first (`convert.py:194-200` `json_safe`).

Keys the shared engine code reads:
- `gguf_kv` (object): `general.architecture` selects the adapter (`src/program/cli/startup.cpp:38-41`); the rest is served
  as GGUF metadata through `register_gguf_view`. `<arch>.block_count` / `<arch>.expert_count` feed the profile key
  (`src/program/generate/adapter.cpp:50-68`).
- `tensors` (object name -> record). `register_gguf_view` (`src/core/model_file.cpp:482-527`) runs on the shared start
  path for every session model (`src/program/generate/adapter.cpp:455, 488`) and **refuses the pack** unless every record
  has: `type_id` non-negative int, `shape` an array of 1 to 4 non-negative ints (`:486-488`; a scalar must be `[1]`),
  `offset` non-negative int, optional `bytes` within the section, optional `section` (default `gguf`) naming an existing
  section in the same part as `gguf` (`:503-514`). A `gguf` section must exist if `tensors` is non-empty.
  `type` (string, ggml name) and `bytes` are also read to label the pack's quant (`src/program/model_registry.cpp:100-112`).
- `name` (only for a "UD-" tag, `model_registry.cpp:56-66`).
- Per model: whatever its loader reads (gemma4: `arch`, `hf_config`; section 3.5).

C++ JSON caveat: **an array keeps only its first 64 items** (`include/basalt/core/model_file.hpp:57`,
`src/core/model_file.cpp:261`); `count` keeps the real length. A per-layer array longer than 64 must be read from the raw
meta text with `pack_json::int_array` (`include/basalt/model/pack_json.hpp:46-66`). MiniCPM-o's 36 layers are fine.

Record shape conventions (all converters):
```json
"tensors": {"blk.0.attn_q.weight": {"type":"F8_E4M3","type_id":44,"shape":[4096,4096],"bytes":16777216,"offset":8192}}
```
`shape` is GGUF order (fastest dimension first): an HF `[rows(out), K(in)]` matrix is `[K, rows]`.

### 1.6 How tensor formats are labelled

By ggml type id + name (`tools/gguf_reader.py:18-26` `GGML_TYPES`, block geometry `:35-47`):

| id | name | bytes | notes |
|---|---|---|---|
| 0 | F32 | 4 n | |
| 1 | F16 | 2 n | |
| 8 | Q8_0 | n/32 x 34 | fp16 scale d = amax/127 then 32 int8 |
| 14 | Q6_K | n/256 x 210 | |
| 30 | BF16 | 2 n | |
| 39 | MXFP4 | n/32 x 17 | |
| 40 | NVFP4 | n/64 x 36 | ggml block form (experts) |
| 43 | F8_E4M3_RAW | n | llama.cpp's F8_E4M3, no scale |
| 44 | F8_E4M3 | n | Basalt's: FP32 scale in a separate `<name>.scale` tensor |
| 45 | NVFP4_PLANES | n/64 x 36 | code plane + tiled scale plane; FP32 scale in `<name>.scale` |
| 46 | MXFP8 | n/128 x 132 | |

Gemma's own table: `checkpoint_gemma4.py:54` `TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4": 40, "F8_E4M3": 44,
"NVFP4_PLANES": 45}`; sizes `:83-85`. Note `tools/gguf_writer.py:23-25` `TYPE_IDS` has no 44/45: a GGUF written by
`GGUFWriter` (the mmproj) cannot hold those two types, and the shared mmproj reader accepts only F32/F16/BF16 anyway.

### 1.7 Minimal valid pack from scratch (Python)

```python
from model_file import ModelWriter, TENSOR_ALIGN
w = ModelWriter("x.basalt")
for name, data in tokenizer_files: w.add_bytes("tokenizer/" + name, data)      # vocab.json, merges.txt, token_type.json, tokenizer.json[, chat_template.jinja]
offs = w.add_parts("gguf", [raw0, raw1, ...], TENSOR_ALIGN)                    # each tensor 4096-aligned
meta = {"format": "basalt", "version": 2, "name": NAME, "arch": ARCH, "converter": {"tool": "..."}, "sources": [...],
        "gguf_kv": {"general.architecture": ARCH, ...}, "tensors": {n: {"type":..,"type_id":..,"shape":[..],"bytes":..,"offset":off}},
        "license": {"name": "Apache License 2.0"}}
w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
w.close()
```

---------------------------------------------------------------------------------------------------------------------------

## 2. Converter control flow and where a `minicpmo` arch plugs in

### 2.1 Two different "arch" mechanisms (important)

1. **GGUF path** (`--gguf`): `tools/convert/arch/` is keyed by the GGUF's `general.architecture`
   (`arch/__init__.py:1, 88-91`). `for_architecture` imports `qwen4exp, deepseek41, hy4flash, glm5next` and falls back to
   `qwen4exp` for any unknown name. Used by `convert.convert()` (`convert.py:254-549`).
2. **Checkpoint path** (`--checkpoint DIR`): dispatch on `config.json["model_type"]` inside `convert.main()`.
   `tools/convert/arch/` is not involved. **Gemma 4 uses this path**; a MiniCPM-o HF checkpoint would too.

### 2.2 `--checkpoint` dispatch (`convert.py`)

- `checkpoint_model_type(d)` `:566-571` returns `json.loads(config.json).get("model_type")`.
- Order of tests in `main()`:
  - `:804` `== "deepseek_v41"` -> `checkpoint_deepseek41.build(a, Job, source_record)`
  - `:812-821` `--sections-from` + `--checkpoint` -> `convert_sources.from_checkpoint(a)` (a glm5next base goes to
    `checkpoint_glm5next`, `convert_sources.py:63-66`)
  - `:825-877` `--checkpoint` alone:
    - `:827-831` refuses `--gguf --mmproj --mtp-* --draft-vocab --stream-shards --dry-run` (and `--dense-q8-0` unless qwen4)
    - `:844-849` `in ("gemma4", "gemma4_unified")` -> `checkpoint_gemma4.build(a, Job, fingerprint, die)`
    - `:850-855` `== "inkling2_loop"` -> `checkpoint_inkling2.build(...)`
    - `:860-865` `== "ernie5_5_moe"` -> `checkpoint_ernie55.build(...)`
    - `:866-870` `in Q4.TEXT_TYPES` (`qwen4moe_spec.py:14`) -> `from_checkpoint(a)`
    - `:871-874` `== "qwen3_5_moe"` -> `checkpoint_qwen35moe.build(...)`
    - `:875-877` **fallthrough: anything else -> `checkpoint_qwen35.build(...)`**. An unregistered `minicpmo` checkpoint
      therefore lands in the qwen35 builder and dies there with "config.json: text model_type minicpmo, expected
      qwen3_5_text" (`checkpoint_qwen35.py:132-133`).
- Flag guards that name gemma4 and would need widening if the same flags are reused: `--mlp-nvfp4` `:701-702` and
  `:842-843`; `--experts-mxfp8` `:703-704`, `:840-841`; `--head` `:845-846` (qwen35 only); `--drafter` help `:667-671`.
- After `main()`: `cut_into_parts()` `:919-931` splits an oversize pack.

### 2.3 Interface a checkpoint arch module provides

Only one symbol is called from `convert.py`:

```python
def build(a, Job, fingerprint, die) -> None     # gemma4 :843, qwen35 :814, qwen35moe :166, inkling2 :751, ernie55 :719
```
(`deepseek41`/`glm5next` use `build(a, Job, source_record)`.) `a` is the argparse namespace; gemma4 reads `a.out,
a.force, a.checkpoint, a.drafter, a.mlp_nvfp4, a.experts_mxfp8, a.name, a.workers`.

Helpers passed in / shared (`convert_job.py`):
- `die(msg)` `:23` raises `SystemExit("convert: ...")`; `fingerprint(path)` `:28-37` sha256 of first+last 64 MiB + size;
  `source_record(path)` `:40`.
- `Job(writer)` `:86-142`: `job.file(name, src, offset=0, size=None)`, `job.bytes(name, data)`,
  `job.chunks(name, iterator, size=None)`, `job.hc8()` (qwen4exp only), `job._report(name, nbytes, secs)`, `job.rows`,
  `job.t0`. `DryWriter` `:45-83` is the `--dry-run` writer (GGUF path only).

The shape every checkpoint builder follows (gemma4 `checkpoint_gemma4.py:843-934`):
1. `ck = C.Checkpoint(dir, single=...)` (`checkpoint_file.py:29-84`).
2. `plan = Plan(ck, ...)` validates config and builds `plan.tensors: dict[pack name -> Tensor]`; raises
   `S.ConvertError` for a checkpoint tensor with no pack counterpart (`:162-165`).
3. `kv = model_kv(...)` -> the `gguf_kv` dict, including `tokenizer_kv(ck)`.
4. `partial, w = S.stage_pack(out); job = Job(w)`.
5. Inside `tempfile.TemporaryDirectory()` and `multiprocessing.Pool(a.workers)`:
   `tokenizer.extract_metadata(kv, tmp)` then `job.file("tokenizer/<name>", p)` for each file `:867-870`;
   `[experts, experts.layout]`; `gguf` via `w.add_parts("gguf", parts, TENSOR_ALIGN)` where a part is
   `Stream(expected_bytes, plan.chunks(name, pool))` for quantised tensors and `plan.float_bytes(name)` for floats
   `:875-883`; `vision/mmproj` from a temp GGUF `:884-887`; `meta` `:894-921`.
6. `w.close()`; on failure unlink the partial; `S.publish_pack(partial, out, a.force)`.

Module-level conventions: `ARCH`, `TYPE_ID`, `Tensor` (with `.form/.type_id/.ne/.expected_bytes()`), `Plan`
(`float_bytes`, `chunks`), `_job(args)` (top-level and picklable: it runs in pool workers), `tokenizer_kv`, `model_kv`,
`mmproj(ck, out, name)`, `LICENSE` map. A subclassable variant exists: `checkpoint_qwen35.build(..., plan_cls=Plan)` with
`Plan.ARCH/TEXT_TYPE/RULES/GLOBALS/keys()/make_kv()/write_sections()` (`checkpoint_qwen35.py:109-127`), used by
`checkpoint_qwen35moe.MoePlan` (`checkpoint_qwen35moe.py:66-80`).

`Checkpoint` facts that matter (`checkpoint_file.py`):
- `.config`, `.text = config.get("text_config", config)` `:39-40` (a flat config such as MiniCPM-o's makes `.text` the
  whole config).
- Files: `*.safetensors` + `tensors/*.safetensors` in the directory; shards must match `model-\d+-of-\d+\.safetensors`
  (or `model.safetensors` with `single=True`) `:41-45`.
- `.t[name] = (path, absolute offset, dtype, shape, bytes)`; `.order` = names in shard/offset order.
- A `.safetensors` file in the directory that is **not** a shard may only hold names matching `SKIP` `:91`
  (`mtp.`, `model.visual.`, experts, ple) or the constructor raises `:59-61`.
- `.values(name)` `:67-77` handles **BF16, F32, I64 only** (F16 and others raise). `.raw(name)` gives bytes.
- Header reader for any safetensors file: `model_sections.read_safetensors_header(path)` `model_sections.py:609-630`.

### 2.4 Interface of a GGUF-path arch (`arch/__init__.py:19-77`) — only if a `--gguf` route is wanted

Attributes: `name`, `form_table`, `not_in_dense`, `own_sections`, `side_sections`, `mmproj_only`, `projector_type`,
`needs_hf_dir`, `dspark_ok`, `sampling_kv` (+ `vision_projector_types`, read by `getattr` at `convert.py:356`).
Methods: `own_section_bytes(name, tensor)`, `form_of(name)`, `native(name, type_name)`, `split_source(model, kv)`,
`mtp_layers(kv)`, `hf_meta(hf_dir)`, `license(kv)` (required), `default_name(first_gguf, kv, sections_from=False)`
(required), `meta_extra(kv, tensors, own)`, `check(kv, own)`, `check_tensors(tensors)`.
Registration: `register(Arch(), *gguf_names)` at module bottom (`:83-85`) **and** the module added to the import in
`for_architecture` (`:90`). Examples: `arch/glm5next.py:64-149`, `arch/hy4flash.py:34-119`.

### 2.5 Files that need a new entry for `minicpmo` (checkpoint route)

Converter only (enough to produce a pack):
1. **New** `tools/convert/checkpoint_minicpmo.py` with `build(a, Job, fingerprint, die)`.
2. `tools/convert/convert.py`: a branch in `main()` before the qwen35 fallthrough at `:875`
   (`if checkpoint_model_type(Path(a.checkpoint)) == "minicpmo": import checkpoint_minicpmo as M; M.build(a, Job,
   fingerprint, die); return`), flag guards as needed, and the usage text in the module docstring (`:1-164`).
   **`convert.py` is 936 lines and the lint limit is 1000** (`tools/check_file_lines.py:17`, run in CI `ci.yml:105`);
   `checkpoint_gemma4.py` is 934 and `checkpoint_qwen35.py` 926, so new logic belongs in the new file.
3. `tools/tokenizer.py`: only if `tokenizer.ggml.pre` is a new name. `PRE_PATTERNS` `:79`, `PRE_SOURCES` `:81`,
   `IGNORE_MERGES` `:84`, `SENTENCEPIECE` `:88`. Trap: a name in `PRE_PATTERNS` but in neither `PRE_SOURCES` nor
   `SENTENCEPIECE` raises `KeyError` at `:399`; a name in none of them silently uses the qwen35 regex (`:123`, `:401`).
4. **New** `tools/convert/test_checkpoint_minicpmo.py` (auto-discovered by `unittest discover -s tools/convert`).
5. Docs by convention: `docs/model-file/minicpmo.md` + a link in `docs/model-file.md`; a "no version change" entry in
   `docs/basalt-file-changelog.md` for any new section or tensor type; the section list comment in
   `include/basalt/core/model_format.hpp:21-42`.
6. Only if a new tensor type id is invented: `tools/gguf_reader.py:18-47` and `tools/gguf_writer.py:23-25`.

Not needed for conversion, needed to run/serve the pack (from `docs/architecture/adding-a-model.md:32-40, 101-111`):
`cmake/models.cmake` `BASALT_BUILTIN_MODELS`; `src/models/minicpmo/` + `include/basalt/models/minicpmo/` (adapter);
`src/models/builtin.cpp`; `src/models/registry_table.cpp` + `tests/program/model_registry_test.cpp`;
`tools/check_benchmarks.py:29` `MODELS` and `docs/models/models.json` (tests `tools/test_model_registry.py`,
`tools/test_model_metadata.py` fail when the three disagree; `models.json` already allows `"audio"` in `input`,
`tools/test_model_metadata.py:26`); `serve/models/__init__.py:91-119` `dialect_for` (raises `ValueError` for an unknown
architecture, so the server refuses the pack) + a dialect module + `serve/tests/test_reasoning_effort.py`
`dialect_services()`; `tools/check_model_layering.py:9-10` `MODELS`/`NAMES`; `data/bench/<arch>`; `data/flags.toml`.

---------------------------------------------------------------------------------------------------------------------------

## 3. Gemma 4: HF names -> pack names, formats, padding, meta

Source: `checkpoint_gemma4.py`. HF prefix `TEXT = "model.language_model."` `:66`. Pack shapes are `[K, rows]`.

### 3.1 Text model map (`Plan.__init__`, `:118-159`)

| HF tensor (after `model.language_model.`) | pack name | type | how |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | BF16 (30) `[h, n_vocab]` | as stored `:118` |
| `embed_tokens.weight` (tied) | `output.weight` | F8_E4M3 (44) `[h, n_vocab]` | per-row scale `:119-120` |
| (same) | `output.scale` | F32 `[n_vocab]` | row amax / 448 `:121-122` |
| `norm.weight` | `output_norm.weight` | F32 `[h]` | `:123` |
| `layers.L.input_layernorm.weight` | `blk.L.attn_norm.weight` | F32 | `:131` |
| `layers.L.self_attn.q_proj.weight` | `blk.L.attn_q.weight` + `blk.L.attn_q.scale` | F8_E4M3 `[h, nq*hd]` + F32 `[1]` | `:132` |
| `layers.L.self_attn.k_proj.weight` | `blk.L.attn_k.weight` + `.scale` | F8_E4M3 `[h, nkv*hd]` | `:133` |
| `layers.L.self_attn.v_proj.weight` | `blk.L.attn_v.weight` + `.scale` | F8_E4M3 | absent when full layer and `attention_k_eq_v` `:134-137` |
| `layers.L.self_attn.o_proj.weight` | `blk.L.attn_output.weight` + `.scale` | F8_E4M3 `[nq*hd, h]` | `:138` |
| `layers.L.self_attn.q_norm.weight` / `k_norm.weight` | `blk.L.attn_q_norm.weight` / `attn_k_norm.weight` | F32 `[hd]` | `:139-140` |
| `layers.L.post_attention_layernorm.weight` | `blk.L.post_attention_norm.weight` | F32 | `:141` |
| `layers.L.pre_feedforward_layernorm.weight` | `blk.L.ffn_norm.weight` | F32 | `:142` |
| `layers.L.mlp.gate_proj.weight` | `blk.L.ffn_gate.weight` + `.scale` | F8_E4M3 `[h, ff_pad]` or NVFP4_PLANES `[h, ff]` | `:143-150` |
| `layers.L.mlp.up_proj.weight` | `blk.L.ffn_up.weight` + `.scale` | same | |
| `layers.L.mlp.down_proj.weight` | `blk.L.ffn_down.weight` + `.scale` | F8_E4M3 `[ff_pad, h]` or NVFP4_PLANES `[ff, h]` | |
| `layers.L.post_feedforward_layernorm.weight` | `blk.L.post_ffw_norm.weight` | F32 | `:151` |
| `layers.L.layer_scalar` | `blk.L.layer_scalar` | F32 `[1]` | `:152` |
| MoE only: `post_feedforward_layernorm_1/_2`, `pre_feedforward_layernorm_2` | `blk.L.post_ffw_norm_1/_2.weight`, `pre_ffw_norm_2.weight` | F32 | `:154-156` |
| MoE only: `router.proj.weight` x `router.scale` / sqrt(h) | `blk.L.ffn_gate_inp.weight` | F32 `[h, n_experts]` | float64 then one rounding `:157-159`, `:251-254` |
| MoE only: `experts.gate_up_proj`, `experts.down_proj`, `router.per_expert_scale` | section `experts` | NVFP4 (40) or MXFP8 (46) blobs | `Experts` `:372-421` |

The assistant drafter (`--drafter`) goes to `assistant.*` with the same rules (`_drafter` `:167-204`); its head is
`assistant.head.weight` per-row F8.

The scale tensor's name is the weight's name with `.weight` replaced by `.scale` (`:232`, `:244`).

### 3.2 Which function makes which format

- **BF16 / F32 float tensors**: `Plan.float_bytes(name)` `:248-270`. Reads via `ck.values` (BF16 or F32 source,
  `_src` `:206-212`), rejects non-finite values, F32 -> `<f4`; BF16 -> requires the low 16 bits to be zero then `>> 16`.
- **F8_E4M3, one FP32 scale per matrix** (attention + MLP): scale `_f8_scale(amax) = float32(amax)/float32(448)`, 1.0 for
  an all-zero matrix `:319-320`; amax from the BF16 bits (`_amax` `:340`, `_row_amax` `:350-368`).
  Codes: `Plan.chunks` `:293-300` -> pool job `_job_f8` `:491-506`, which maps BF16 bit patterns through a 65536-entry LUT
  `_f8_lut(scale)` `:323-334` = `Q.e4m3_round(bf16_value / scale)` in float64 (`fp8_fp4_codecs.py:105-127`: to nearest,
  ties to even code, saturate at 448, no -0). `ROWS_PER_JOB = 4096` `:58`. Source must be BF16 (`_f8` `:224`).
- **F8_E4M3 rows, one FP32 scale per row** (the head): scales `Q.f8q_row_scales(row_amax)`
  (`checkpoint_qwen35.py:368-371`: `amax/448`, 1 for a zero row); codes `_job_f8rows` `:509-557`
  (`x / scale[row]` in float64, then E4M3 rounding). See section 4.4.
- **NVFP4_PLANES** (`--mlp-nvfp4`): tensor scale `Q.fp4q_global(amax)` (`checkpoint_qwen35.py:374-376`); codes+scales by
  the shared job `Q._job(("fp4q", path, off, K, row0, rows, gs))` (`checkpoint_qwen35.py:457-464`) ->
  `Q.fp4q_bf16` `:386-390` -> GPU `fp4q_cuda.rows_bf16` or CPU `fp4q_rows`; the code chunks are written first, then
  `Q.nvfp4_scale_tiles(all scales)` (`checkpoint_gemma4.py:278-288`). `FP4_ROWS_PER_JOB = 512` `:62`.
- **NVFP4 (type 40) expert blobs**: `_expert_blobs` `:446-463` -> `_nvfp4_matrix` `:424-427` -> `Q.fp4q_bf16` +
  `C.nvfp4_rows` (`checkpoint_experts.py:15-30`), then FP32 tail `{s_gate, s_up, s_down * per_expert_scale, 0}`.
- **MXFP8 (type 46) expert blobs**: `_expert_blobs_mxfp8` `:430-443` -> `C.mxfp8_matrix` (`checkpoint_experts.py:93`).
- **Q8_0**: not used by Gemma 4. Where used (qwen35 drafter BF16 projections, qwen4 dense): `S.q8_0`
  (`quant_codecs.py:59-103`, ggml reference rounding, blocks of 32, fp16 `d = amax/127`); rows must be multiples of 32.

### 3.3 Padding and divisibility rules

- F8 matrices: `K` (pack `ne[0]`) must be a multiple of `PAD = 128` (`:65`, check `:228-229`).
- F8 MLP: inner width `ff` padded to `ff_pad = pad_to(ff, 128)` (`:74-75`, `:108`): gate/up get zero **rows**
  (`pad_rows=ff`), down gets zero **columns** (`pad_cols=ff`) (`:148-150`). `_job_f8` fills padding with the LUT's code
  for 0 (`:494-506`).
- `--mlp-nvfp4`: no padding; `hidden_size` and `intermediate_size` must be multiples of `FP4_K = 256` (`:110-112`), and
  each matrix needs rows % 128 == 0 and K % 256 == 0 (`:241-242`).
- NVFP4 experts: `hidden_size` and `moe_intermediate_size` multiples of 64 (`:380-381`); MXFP8: hidden % 128 (`:382-383`),
  down rows zero-padded to whole 128-value blocks (`:388`, `:440-441`).
- Engine-side mirror (`src/models/gemma4/model.cpp`): `mat()` `:271-303` requires type 44 with `bytes == rows*K` or type
  45 with `nvfp4p::bytes(rows, K)`, rank 2, `shape[0] == K`, and an F32 `<name>.scale` of `[1]` or `[rows]`;
  `n_ff_pad % 128` `:378`; `n_embd % 128` (`pack.cpp:81`).
- Config guards: `attention_bias False`, `hidden_size_per_layer_input 0`, `num_kv_shared_layers 0`,
  `use_double_wide_mlp False`, `hidden_activation gelu_pytorch_tanh`, `tie_word_embeddings True` (`:99-103`).

### 3.4 Sections of a Gemma 4 pack, in write order

`tokenizer/chat_template.jinja`, `tokenizer/merges.txt`, `tokenizer/token_type.json`, `tokenizer/tokenizer.json`,
`tokenizer/vocab.json` (sorted names, `:869-870`), `experts`, `experts.layout` (MoE only), `gguf`,
`vision/mmproj` (when `has_vision`), `meta`.

### 3.5 `meta` of a Gemma 4 pack (`:894-920`) and what the C++ loader reads

Written: `format, version, name, arch, converter, sources[], gguf_kv, tensors, license{name}, hf_config (whole
config.json), assistant, vision{projector, source}, checkpoint{dir, config_sha256, experts, projections, mlp?, head,
router}`.

Read by the engine:
- `arch == "gemma4"` (`src/models/gemma4/pack.cpp:19-23`).
- `gguf_kv["gemma4.*"]` (`pack.cpp:41-76`), all required unless noted: `block_count, embedding_length,
  feed_forward_length, attention.head_count, attention.head_count_kv, attention.head_count_kv_full,
  attention.key_length, attention.key_length_full, attention.sliding_window, attention.k_eq_v,
  attention.sliding_window_pattern (bool array, one per layer), attention.layer_norm_rms_epsilon, rope.freq_base,
  rope.freq_base_swa, rope.partial_rotary_factor, final_logit_softcapping, embedding_scale, image_token_id,
  context_length`; optional `expert_count, expert_used_count, expert_feed_forward_length`, `assistant.*`.
  Written by `model_kv` `:653-727`.
- `gguf_kv["tokenizer.ggml.tokens"]` array **count** -> `n_vocab` (`pack.cpp:76`).
- `tensors` (type_id, shape, bytes, offset, optional section) (`pack.cpp:110-126`).
- `hf_config.vision_config.default_output_length` -> image cells (`pack.cpp:106-109`).
- Sections by name: `vision/mmproj` (`:105`), `experts`, `experts.layout` (`:129-152`).
- Adapter-level: `validate_meta` needs non-zero `gemma4.block_count, embedding_length, attention.head_count,
  attention.sliding_window, feed_forward_length` (`meta.hpp:19-27`); `gemma4.assistant.draft_tokens`
  (`adapter.cpp:84-86`).
- Server: `meta.name`, `gguf_kv["general.architecture"]`, `general.sampling.{temp,top_p,top_k,min_p,penalty_repeat,
  penalty_last_n}`, `tokenizer.chat_protocol`/`tokenizer.ggml.pre` (`serve/engine/modelfile.py:20-23, 56-59, 112-116`).
- Nothing reads `license`, `sources`, `converter`, `checkpoint`.

---------------------------------------------------------------------------------------------------------------------------

## 4. NVFP4 and FP8 as basalt stores them

### 4.1 Number formats

- **E2M1** (4-bit code): magnitudes `[0, .5, 1, 1.5, 2, 3, 4, 6]` in bits 0-2, sign in bit 3
  (`checkpoint_qwen35.py:54`). Rounding `e2m1_round` `fp8_fp4_codecs.py:233-237` (to nearest, ties to the even code,
  saturating; no -0).
- **E4M3** (8-bit, finite-only, bias 7): sign bit 7, exponent bits 6-3, mantissa bits 2-0; exponent 0 is subnormal
  `m/8 * 2^-6`; largest finite 448 (code 0x7E); 0x7F/0xFF are NaN (`quant_codecs.py:117-124`).
  **UE4M3** = codes 0..126, the non-negative finite values (`checkpoint_qwen35.py:55`).

### 4.2 NVFP4 rounding rule (same for experts, MLP planes, `--head nvfp4`)

`fp8_fp4_codecs.fp4q_rows(x[rows, K] float32, gs, col_weight=None) -> (codes U8 [rows, K/2], scales U8 [rows, K/16])`
`:240-359`:
- **Block size 16 values**, each with one UE4M3 scale byte.
- **Tensor scale** `gs` (FP32, one per matrix) = `amax / (6 * 448)`, 1 for an all-zero matrix
  (`fp4q_global`, `checkpoint_qwen35.py:374-376`).
- Per group: start code `c0 = ue4m3_round(group_amax / (6 * gs))`, try `c0 + d` for `d` in `FP4Q_STEPS = range(-8, 17)`
  in order of `|d|` (`:11-12`), clipped to 0..126; keep the code of least squared error (first on ties).
  "Half to four times amax / 6" in the docs is this window.
- Codes: `e2m1_round(x / (UE4M3[scale] * gs))`, packed two per byte: value `2i` in the low nibble of byte `i`, `2i+1` in
  the high nibble (`:355-356`).
- Decode: `value = E2M1[code] * UE4M3[scale] * gs`.
- GPTQ variant with a Hessian: `fp4q_gptq` (`checkpoint_qwen35.py:393-423`); not used by Gemma 4.

Measured here (CPU, one process, numpy): `fp4q_rows` on 512 x 4096 took 0.43 s, about 4.9 M values/s; relative RMS error
on Gaussian data 8.1 % (F8 per-matrix: 2.6 %). The 36-byte-per-64-values size and the tile index formula were checked.

### 4.3 Two on-disk layouts

**Type 45 `NVFP4_PLANES`** (dense matrices; `docs/model-file/qwen38-27b.md:56-68`,
`include/basalt/kernels/nvfp4_planes.hpp:1-40`): one tensor of `rows*K/64*36` bytes, `rows % 128 == 0`, `K % 64 == 0`
(`fits`, `nvfp4_planes.hpp:28-30`; gemma additionally wants `K % 256`):
- codes plane: `rows*K/2` bytes at offset 0, row-major, as produced by `fp4q_rows`;
- scales plane: `rows*K/16` bytes right after, in 512-byte tiles of 128 rows x 4 groups, tiles row-block major; scale of
  (row r, group g) at `((r/128)*(K/64) + g/4)*512 + (r%32)*16 + ((r%128)/32)*4 + g%4`;
- the FP32 tensor scale is a separate F32 `[1]` tensor `<name>.scale`.
Writer: `checkpoint_qwen35.nvfp4_scale_tiles(sc)` `:487-491`
(`sc.reshape(rows//128, 4, 32, groups//4, 4).transpose(0, 3, 2, 1, 4)`), called from `checkpoint_gemma4.py:287` and
`checkpoint_qwen35.py:349`. Test: `test_checkpoint_gemma4.py:457-508`.

**Type 40 `NVFP4`** (ggml blocks, used for routed-expert blobs): 36 bytes per 64 values = 4 UE4M3 scale bytes then 32
code bytes where sub-block `s` keeps value `j` in the low nibble of byte `8s+j` and value `j+8` in the high nibble.
Writer: `checkpoint_experts.nvfp4_rows(codes, scales)` `:15-30`. Row bytes: `model_sections.nvfp4_row_bytes` `:411`.
Per expert the blob is `[gate | up | down]` + 16-byte FP32 tail (`NVFP4_TAIL`, `model_sections.py:408`).
The engine refuses a 27B pack whose MLP/head are type 40 (`docs/model-file/qwen38-27b.md:26-27`): dense matrices use 45.

### 4.4 Numpy and CUDA paths

- **numpy (default, no GPU needed)**: `fp4q_rows` above.
- **CUDA, ctypes**: `tools/convert/fp4q_cuda.py` + `fp4q_cuda.cu`. `rows_bf16(u16, rows, cols, gs)` `fp4q_cuda.py:44-56`
  loads `tools/convert/libfp4q_cuda.so` (or `fp4q_cuda.dll`) and returns `None` when the library is not built, no GPU
  answers, or in a forked child (`:20-41`); `Q.fp4q_bf16` then falls back to numpy (`checkpoint_qwen35.py:386-390`).
  Bit-identical to numpy by construction (float32, no FMA, numpy's pairwise sum order; `fp4q_cuda.cu:1-3`). Build:
  `nvcc -O3 -fmad=false -arch=sm_120 -I../../include -Xcompiler -fPIC --shared -o libfp4q_cuda.so fp4q_cuda.cu`
  (`fp4q_cuda.cu:4-6`). Takes **BF16 bits** as input.
- **CUDA, torch**: `tools/convert/nvfp4_gptq_cuda.py` (`import torch` at module top `:6`, `DEV = "cuda"`): batched
  `rows`, `gptq`, `quantize` `:71-138`. Only imported lazily by `checkpoint_experts.py:483` for
  `convert.py --expert-device cuda` (Qwen4 experts). Not bit-identical ("a few codes may differ", `:3`). torch is not in
  `pyproject.toml`.

### 4.5 FP8 rows for the output head

- Layout: `output.weight` type 44 `[K, rows]`, one E4M3 byte per value, row-major; `output.scale` F32 `[rows]`.
- Scale per row: `amax(row) / 448`, 1 for an all-zero row (`f8q_row_scales`, `checkpoint_qwen35.py:368-371`).
- Codes: `e4m3_round(x / scale[row])` with the division in float64.
- Writers: gemma4 `Plan.chunks` how `"rows"` `checkpoint_gemma4.py:289-292` -> `_job_f8rows` `:509-557` (K % 128);
  qwen35 form `F8Q`: `checkpoint_qwen35.py:212-215` (K % 256 required), job `"f8q"` `:449-456`,
  `scale_value` `:275-284`. numpy only; there is no CUDA path for FP8.
- Row count is unconstrained for F8 rows (for NVFP4_PLANES it must be a multiple of 128).
- Another per-row FP8 rounding exists for hyper-connections (`fp8_row_quantize`, `checkpoint_tensors.py:496-547`, BF16
  scale, keeps -0); not the head's.

---------------------------------------------------------------------------------------------------------------------------

## 5. The vision tower: `vision/mmproj` as a llama.cpp clip GGUF

- Writer for Gemma 4: `checkpoint_gemma4.mmproj(ck, out, name)` `:765-818`, using `tools/gguf_writer.GGUFWriter`
  (`gguf_writer.py:80-111`: `add(key, value, type)`, `add_raw(name, shape_gguf_order, type_name, bytes)`, `write(path)`).
  `build` writes it to a temp file and stores it whole: `job.file("vision/mmproj", mp)` `:884-887`.
  Qwen3-VL equivalent: `checkpoint_qwen35.mmproj` `:582-626` (+ `vision/text_vocab` via `text_vocab` `:629-643`);
  Inkling: `checkpoint_inkling2.mmproj` `:702`.
- Keys Gemma writes (`:779-794`): `general.architecture="clip"`, `general.type="mmproj"`, `general.name`,
  `clip.has_vision_encoder=true`, `clip.vision.projector_type="gemma4v"`, `clip.vision.projection_dim` (text hidden),
  `clip.vision.image_size=224` (unused), `clip.vision.patch_size`, `clip.vision.embedding_length`,
  `clip.vision.feed_forward_length`, `clip.vision.block_count`, `clip.vision.attention.head_count`,
  `clip.vision.attention.layer_norm_epsilon`, `clip.vision.projector.scale_factor`, `clip.vision.rope.freq_base`,
  `clip.vision.image_mean` / `image_std` (array:f32 of 3).
- Tensor map: `VISION_BLOCK` `:738-752` (`v.blk.N.{ln1,attn_post_norm,ln2,ffn_post_norm,attn_q_norm,attn_k_norm}.weight`
  F32; `attn_q/k/v/out.weight`, `ffn_gate/up/down.weight` BF16), `VISION_GLOBAL` `:753-758` (`v.position_embd.weight`,
  `v.std_bias`, `v.std_scale` F32; `mm.input_projection.weight` BF16), `v.patch_embd.weight` F32 conv
  `[out][channel][row][column]` `:809-812`. Unknown vision tensors are refused `:804-808`.
- What the shared C++ reader requires (`src/vision/mmproj.cpp:110-283`, `Mmproj::open(range, err, projector)`):
  GGUF magic and version 3; `general.architecture == "clip"`; `clip.projector_type` **or** `clip.vision.projector_type`
  equal to the string the model passes (`:175-182`); required numbers `clip.vision.image_size, patch_size,
  embedding_length, feed_forward_length, block_count, attention.head_count, projection_dim` (`:199-210`); optional
  `clip.vision.spatial_merge_size` or `clip.vision.projector.scale_factor` (default 2), `image_min_pixels`,
  `attention.layer_norm_epsilon` (1e-6), `rope.freq_base`; `embd % heads == 0` and positive sizes (`:217-221`);
  `clip.vision.image_mean` / `image_std` arrays of exactly 3, std > 0 (`:222-231`); optional `general.alignment` (power of
  two, default 32); tensors of rank <= 4 and type **F32 (0), F16 (1) or BF16 (30) only** (`:268-269`).
- Projector type strings that exist: `"qwen3vl_merger"` (default, `include/basalt/vision/mmproj.hpp:44`; written with key
  `clip.projector_type`, `checkpoint_qwen35.py:591`), `"gemma4v"` (`src/models/gemma4/vision.hpp:19`), `"inkling2v"`
  (`src/models/inkling2/vision.hpp:18`), `"deepseek41v"` (`src/models/deepseek41/model.cpp:488`,
  `arch/deepseek41.py:86`), `"hy_v4_flash"` (`src/models/hy4flash/vision.hpp:32`, `arch/hy4flash.py:41`), `"glm5v"`
  (`arch/glm5next.py:68`; converter-side check only). There is **no resampler/MiniCPM projector string** and the shared
  encoder (`src/vision/encoder_cuda.cu:259-260, 345-376, 465-481, 563-570`) picks its variant from tensor presence
  (`v.class_embd`, `mm.input_projection.weight`); none is a perceiver resampler.
- GGUF-path helper `pack_vision.py`: `vision_sections(mmproj_path, native_paths, fix_types)` `:156-170` returns
  `vision/mmproj` (optionally with F16 tensors rewritten to BF16/F32, `projector_target_type` `:25-31`,
  `rewrite_projector_types` `:55-78`) and `vision/text_vocab` (a metadata-only GGUF, `vocab_only_gguf` `:144-153`).
  `convert.py:282-287` checks an `--mmproj` file only by searching its first 1 MiB for the projector string.
- `meta.vision` for Gemma: `{"projector": "gemma4v", "source": "..."}` or `null` (`:905`); informational.

---------------------------------------------------------------------------------------------------------------------------

## 6. Tiny synthetic packs and tests that run without CUDA

### 6.1 How tiny packs/checkpoints are produced

- `tools/convert/glm5next_tiny_pack.py` (`:22-46`): builds a tiny GGUF with
  `test_convert_glm5next.Glm5NextTest("gguf").gguf(path, runnable=True, ...)` (`test_convert_glm5next.py:116-119`, uses
  `GGUFWriter`), stubs `convert.export_tokenizer` to write `tokenizer/tokenizer.json = {}`, builds a fake argparse
  namespace and calls `convert.convert(args)`. CLI: `python3 tools/convert/glm5next_tiny_pack.py [out.basalt]
  [--quant-dense] [--embed-type F32|Q8_0]`, default out `/tmp/glm5next_tiny.basalt`. Used by a C++ test
  (`tests/models/glm5next/cache_buf_test.cpp:39-40`) and by `test_checkpoint_glm5next_nvfp4.py:84`.
  Output here: 11 sections, 29.4 MB.
- Checkpoint-route fixtures: `test_checkpoint.write_safetensors(path, {name: (dtype, shape, raw_bytes)})`
  (`tools/convert/test_checkpoint.py:36-44`) plus hand-written `config.json`, tokenizer files, README front matter.
  - Gemma 4 pieces: `test_checkpoint_gemma4.py` `Fixture` `:37-69` (vision), `_write_moe_checkpoint` `:403-424`,
    MLP planes `:457-508`. It tests `G.mmproj`, `G.Experts`, `G.Plan.chunks`, `G._job`; **there is no end-to-end
    `G.build` test** and no Gemma tokenizer fixture.
  - Best end-to-end template: `test_checkpoint_qwen35.py` `Fixture` `:68-217` (weights, `config.json`,
    `generation_config.json`, `README.md`, `preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`), then
    `subprocess.run([sys.executable, convert.py, "--checkpoint", ck, "--out", out, "--workers", "2"])` `:261-262`, read
    back with `ModelFile` + `GGUFFile` (`Pack` `:220-249`).
- C++ tests write packs by filling `FileHeader`/`SectionEntry` directly (`src/models/ernie55/pack_test.cpp:77`,
  `src/models/deepseek41/pack_test.cpp:53`, `src/models/inkling2/walk_test.cpp:180`).

### 6.2 Python version and dependencies (`pyproject.toml`)

`requires-python = ">=3.12"` (CI uses 3.12, `.github/workflows/ci.yml:106-108`). Runtime: `numpy==2.5.3, jinja2==3.1.6,
markupsafe==3.0.3, regex==2026.9.10, pyyaml==6.0.3, tqdm==4.70.1, pillow==12.3.0, pypdf==7.0.1, psutil==7.2.2`.
Test group: `safetensors==0.8.0, pytest==9.1.1, pytest-xdist==3.9.0`. `[tool.uv] package = false`.
**No torch, no CUDA package.** The converter and its tests need numpy and regex only. The system `python3` here is 3.9
and cannot even import the tools (`str | None` annotations evaluated at runtime, e.g. `tools/check_file_lines.py:48`).

### 6.3 Exact commands (from CI, `.github/workflows/ci.yml:109-126`)

```sh
uv sync --locked --inexact --group test            # CI: python -m pip install uv==0.12.19 && uv sync ...
.venv/bin/python -m unittest discover -s tools/convert -p "test_*.py"          # converter tests
.venv/bin/python -m unittest discover -s tools/convert -p "test_checkpoint_gemma4.py"   # one file
.venv/bin/python -m unittest discover -s tools/migrations -p "test_*.py"
.venv/bin/python -m pytest tools/test_tokenizer.py tools/test_model_metadata.py tools/test_model_registry.py \
    tools/test_iq_fixture.py tools/test_release_manifest.py -q      # CI adds -n auto --dist worksteal and more files
.venv/bin/python tools/convert/glm5next_tiny_pack.py /some/tmp/tiny.basalt
```
Each test file also runs directly (`python3 tools/convert/test_checkpoint_gemma4.py`).

### 6.4 Result on this machine (no CUDA, no torch)

`unittest discover -s tools/convert -p "test_*.py"`: **Ran 529 tests in 82.8 s, OK (skipped=7)**. The skips:
- `test_checkpoint_qwen4moe.CudaExpertsTest` x2: "needs torch with a CUDA GPU" (`test_checkpoint_qwen4moe.py:392-400`)
- `test_fp4q_cuda.Fp4qCudaTest.test_gpu_matches_cpu_reference_bit_for_bit_when_available`: library not built / no GPU
- `test_convert_qwen4exp_gguf.TinyGgufTest` x3: needs `BASALT_QWEN4_GGUF_DIR`
- `test_tiktoken_tokenizer.RealVocabularyTest.test_golden_ids`: needs `BASALT_QWEN4_DIR`
`test_checkpoint_gemma4.py` alone: 13 tests, 0.6 s. Migration tests: 18 OK. The five pytest files: 25 passed, 2 skipped.
So every converter test is pure numpy/CPU except those three GPU-gated ones. ("FAIL ..." lines in the log are the
expected output of verify-pack negative tests.) I ran with `PYTHONDONTWRITEBYTECODE=1` and a scratch `TMPDIR`;
`git status` stayed clean.

Python files under `tests/` (30 of them, e.g. `tests/program/grammar_engine_test.py`, `split_vision_test.py`) all drive a
built engine binary with a real pack and a GPU; none runs without CUDA. Two read tokenizer sections back with
`model_file.ModelFile` (`grammar_engine_test.py:28-37`).

---------------------------------------------------------------------------------------------------------------------------

## 7. Tokenizer, chat template, token names

### 7.1 Stored

- `gguf_kv` (inside `meta`) carries the llama.cpp-style tokenizer metadata: `tokenizer.ggml.model = "gpt2"`,
  `tokenizer.ggml.pre`, `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`,
  `tokenizer.ggml.{eos,padding,bos}_token_id`, `tokenizer.ggml.add_bos_token`, `tokenizer.chat_template`, optional
  `tokenizer.chat_protocol`.
  - Qwen-family builder: `checkpoint.tokenizer_kv(ck, pre_name="qwen35", split=QWEN35_HF_SPLIT, n_vocab=None)`
    `checkpoint.py:70-141`. Reads `tokenizer.json` (+ `tokenizer_config.json`, `generation_config.json`,
    `chat_template.jinja` or `tokenizer_config["chat_template"]`). Requires `model.type == "BPE"` `:90` and the
    pre-tokenizer's `Split` regex list to equal `[split]` exactly `:93-95`. Token types `:43`: NORMAL 1, CONTROL 3,
    USER_DEFINED 4, UNUSED 5; an added token is CONTROL when `special` or spelled `<|...|>`, else USER_DEFINED
    `:110-112`; missing ids become `[PADn]` UNUSED `:104-107`; an id >= `vocab_size` is an error `:100-101`.
  - Gemma builder (SentencePiece-style BPE): `checkpoint_gemma4.tokenizer_kv` `:580-649` (`pre = "gemma4"`, byte-fallback
    tokens type 6).
- Sections `tokenizer/<file>`: written by `tools/tokenizer.extract_metadata(kv, out_dir)` `tools/tokenizer.py:381-414`
  from that same dict: `vocab.json` (token -> id), `merges.txt` (one pair per line, LF), `token_type.json`,
  `tokenizer.json` (a small config: `model, pre, vocab_size, n_merges, special_ids, add_bos_token, pre_pattern(s),
  pre_pattern_source`; not the HF file), and `chat_template.jinja` when `tokenizer.chat_template` is set.
  `Tokenizer.from_metadata` `:164-177` requires `tokenizer.ggml.model == "gpt2"`.

### 7.2 Read back

- Server: `serve/engine/modelfile.py:62-69` reads the five `tokenizer/*` sections (`tokenizer/vocab.json` is required);
  `serve/server.py:350-370` rebuilds `tools/tokenizer.Tokenizer(tokens, merges, types, pre=...)` with `pre` from
  `tokenizer/tokenizer.json`; `serve/server.py:505-507` takes `tokenizer/chat_template.jinja` or falls back to the bundled
  `serve/chat_template.jinja`; the dialect comes from `gguf_kv["general.architecture"]`.
- Engine: `src/program/serve/protocol.cpp:279-300` reads `tokenizer/vocab.json`, `merges.txt`, `token_type.json`,
  `tokenizer.json` and picks the pre-tokenizer by **searching the text for `"pre": "<name>"`** among the adapter's
  `pretokenizers()`. Engine pre-tokenizer names in the tree: `qwen35` (`src/models/qwen35/adapter.cpp:18`), `gemma4`,
  `hy_v4`, `joyai-llm`, `inkling2`, `glm4/glm5`, `qwen4`, `ernie55`.
- **Token names are not stored as a record.** The adapter names token texts (`model::TokenNames`,
  `include/basalt/model/adapter.hpp:557-566`: `eos[]`, `turn`, `image_pad`, `video_pad`, `reply_role`, `system_role`) and
  the engine looks each text up in `tokenizer/vocab.json` (`src/program/cli/startup.cpp:69-104`). Qwen's shared set:
  `{"<|endoftext|>", "<|im_end|>"}, "<|im_start|>", "<|image_pad|>", "<|video_pad|>", "assistant", "system"`
  (`include/basalt/program/qwen_forms.hpp:37-39`). Model-specific ids travel in `gguf_kv`
  (`gemma4.image_token_id`; qwen35 `image_token_id, video_token_id, vision_start_token_id`,
  `checkpoint_qwen35.py:548-550`).

---------------------------------------------------------------------------------------------------------------------------

## 8. Licence handling

- No reader: nothing in `src/` or `serve/` reads `meta.license`. It is provenance carried in the pack.
- Checkpoint route (gemma4, qwen35, inkling2, ernie55): **name only**. `kv["general.license"]` comes from the model
  card's YAML front matter (`C.front_matter(README.md)` `checkpoint.py:50-67`; gemma `:675-676`), then
  `meta["license"] = {"name": LICENSE.get(lic, lic)}` with `LICENSE = {"apache-2.0": "Apache License 2.0", "gemma":
  "Gemma Terms of Use"}` (`checkpoint_gemma4.py:822, 893, 902`). No text is embedded. `meta.hf_config` holds the whole
  `config.json`.
- GGUF route: `arch.license(kv)` returns `{"name", "text", optional "quantized_by"}` with the **full text**:
  qwen4exp `arch/qwen4exp.py:128-137` (Apache text from `tools/convert/qwen4-apache-2.0.txt` when
  `general.license == "apache-2.0"`, else `qwen-community-license-1.0.txt`), deepseek41 and glm5next an inline MIT string
  (`arch/glm5next.py:19-41, 76-80`), hy4flash the `LICENSE` file of `--hf-dir` (`arch/hy4flash.py:58-74`,
  merged at `convert.py:512-519`, which also adds `hf/config.json` and `hf/LICENSE` to `sources` with SHA-256).
- `verify_pack.py:564-565` (and `hy4flash_bf16.py:565-566`) fail a pack whose `meta.license.text` is empty, but
  `convert.py --verify` only handles GGUF-sourced packs. Test: `tools/convert/test_qwen4exp_license.py`.
- For MiniCPM-o (Apache-2.0): following Gemma gives `{"name": "Apache License 2.0"}` automatically from the README front
  matter (`license: apache-2.0`, ref clone). To embed text as the GGUF route does, note that
  `tools/convert/qwen4-apache-2.0.txt` carries "Copyright 2026 Alibaba Cloud" in its appendix (line 190), so it is Qwen's file, not a
  neutral one, and the MiniCPM-o repo root has **no LICENSE file** (ref clone listing). A neutral Apache-2.0 text would
  have to be added; whether a NOTICE for the components (SigLIP2, Whisper, CosyVoice2, Qwen3) is wanted is a project
  decision I could not determine from the tree.

---------------------------------------------------------------------------------------------------------------------------

## 9. Extra modules a pack has never held (audio encoder, TTS)

### 9.1 Is the section list open-ended? Yes.

- Writer: only name length < 64 bytes, uniqueness, at most 511 sections, optional size limit
  (`tools/model_file.py:98-107, 115-117`).
- Python reader: any names (`model_file.py:374-382`).
- C++ `ModelFile::open`: bounds and alignment only, no name check (`src/core/model_file.cpp:395-410`).
- `model_sources` (`:535-549`) fills a fixed struct of known names but is a convenience; a model reads
  `file.range("any/name")` itself (gemma: `pack.cpp:105`).
- Stated policy: "The engine ignores sections it does not name" (`docs/basalt-file-changelog.md:54-55, 60`).
- Server: reads `tokenizer/*` and checks `vision/mmproj` only (`serve/engine/modelfile.py`).
- `verify_pack.py` iterates whatever sections exist (`:263-269`).
- No fixed-set validation found anywhere (searched `tools/`, `serve/`, `src/core`, `src/program`).

### 9.2 Existing precedents for "extra" payloads

- A: more tensors in `gguf` under a prefix, listed in `meta.tensors`: `assistant.*` (gemma4), `dflash.*`, `mtp.*` (qwen35).
- B: a whole GGUF as a section: `vision/mmproj`, `vision/text_vocab`, `dspark/gguf`.
- C: a whole safetensors file as a section with its tensor table in meta: `dfly` (`tools/convert/dfly_attach.py:69-105`,
  `meta.dfly2 = {"section", "format": "safetensors", "bytes", "tensors": {name: {dtype, shape, offset, bytes}}}`),
  `dflash2`, `dmtp`.
- D: a tensor in `meta.tensors` with `"section": "<own section>"` (the Engram table, `convert.py:414-415`).

### 9.3 Real constraints to respect

1. `meta.tensors` is validated as a whole on the shared start path (section 1.5): rank 1-4, same part as `gguf`,
   non-negative ints. Whisper conv weights (rank 3) are fine; anything of rank 5 or a rank-0 scalar must be reshaped or
   kept out of `meta.tensors` (route B or C).
2. The C++ meta parser truncates arrays to 64 items (section 1.5).
3. The shared mmproj reader accepts only F32/F16/BF16 tensors and needs the `clip.vision.*` key set (section 5); an audio
   GGUF section would need its own reader or the same key conventions.
4. Multi-part packs: a loader that calls `file.open(path, err)` without `allow_parts` (gemma4 `pack.cpp:17`) refuses
   parts; only `gguf` + tensor-named sections are glued (`model_file.py:435-441`). Irrelevant below 480 GB.
5. `--sections-from` / splice flows copy only `mtp/`, `vision/`, `dspark/`, `dfly`, `dflash2`
   (`convert.py:418-431`, `convert_sources.py:173-187`): a new `audio/...` or `tts/...` section would not be carried by
   those flows (not used by a from-checkpoint build).
6. `Checkpoint.values` reads BF16/F32/I64 only; the Gemma F8/NVFP4 job functions read **BF16 bits by file offset**
   (`np.memmap(dtype="<u2")`, `checkpoint_gemma4.py:357, 498, 529`; `checkpoint_qwen35.py:459`). A tensor stored as F32
   or F16 cannot go through them unchanged (`fp4q_rows` and `e4m3_round` themselves take float arrays).
7. F8 has no bias slot: biases must be separate F32 tensors (the vision GGUFs do this, `checkpoint_qwen35.py:559-573`).
8. Line limit 1000 per source file (section 2.5).
9. The engine side does not exist: no `minicpmo` adapter, no audio/TTS loader, no resampler encoder, no server dialect.
   A pack can be written and read back with `ModelFile` today, but `basalt --model` would answer with the
   unavailable-architecture error (`src/program/cli/startup.cpp:41-46`). Tensor names/forms for the new modules are
   therefore a design choice not constrained by existing C++.

### 9.4 Facts from the MiniCPM-o 4.5 reference clone (LFS pointers; weights and real tokenizer.json absent)

Path: `/private/tmp/claude-501/s/245218699731/scratchpad/minicpmo-ref`.
- `config.json`: `model_type = "minicpmo"`, `version = "4.5"`, **flat** LLM config (no `text_config`):
  `hidden_size 4096, num_hidden_layers 36, num_attention_heads 32, num_key_value_heads 8, head_dim 128,
  intermediate_size 12288, rms_norm_eps 1e-6, rope_theta 1000000, max_position_embeddings 40960, hidden_act silu,
  attention_bias false, tie_word_embeddings false, vocab_size 151748, torch_dtype bfloat16, bos 151643, eos 151645`.
  Sub-configs: `vision_config` (siglip: hidden 1152, 27 layers, 16 heads, intermediate 4304, patch 14, image_size 980),
  `audio_config` (whisper: d_model 1024, 24 encoder layers, 16 heads, ffn 4096, 80 mel bins, 1500 positions),
  `tts_config` (`minicpmtts`: hidden 768, 20 layers, 12 heads, intermediate 3072, num_audio_tokens 6562,
  num_text_tokens 152064), `query_num 64`, `audio_pool_step 5`.
- `model.safetensors.index.json`: 1414 tensors, `total_size 18743575332`, four shards `model-0000N-of-00004.safetensors`
  (matches `Checkpoint`'s shard regex). Prefix counts: `llm` 399, `vpm` 437, `resampler` 13, `apm` 367,
  `audio_projection_layer` 4, `tts` 194.
  - LLM names: `llm.model.embed_tokens.weight`, `llm.lm_head.weight` (untied), `llm.model.norm.weight`,
    `llm.model.layers.N.{input_layernorm,post_attention_layernorm}.weight`,
    `llm.model.layers.N.self_attn.{q,k,v,o}_proj.weight`, `...self_attn.{q,k}_norm.weight`,
    `llm.model.layers.N.mlp.{gate,up,down}_proj.weight`. Same leaf names as Gemma's map minus `pre/post_feedforward`
    norms and `layer_scalar`; the prefix differs (`llm.model.` vs `model.language_model.`).
  - `vpm.embeddings.{patch_embedding.weight,patch_embedding.bias,position_embedding.weight}`,
    `vpm.encoder.layers.N.{layer_norm1,layer_norm2}.{weight,bias}`, `...mlp.{fc1,fc2}.{weight,bias}`,
    `...self_attn.{q,k,v,out}_proj.{weight,bias}`, `vpm.post_layernorm.{weight,bias}`.
  - `resampler.{query, proj, kv_proj.weight, attn.in_proj_weight, attn.in_proj_bias, attn.out_proj.{weight,bias},
    ln_q.*, ln_kv.*, ln_post.*}` (no stored pos-embed).
  - `apm.{conv1,conv2}.{weight,bias}`, `apm.embed_positions.weight`, `apm.layer_norm.*`,
    `apm.layers.N.{fc1,fc2}.{weight,bias}`, `...{self_attn_layer_norm,final_layer_norm}.{weight,bias}`,
    `...self_attn.{q,v,out}_proj.{weight,bias}`, `...self_attn.k_proj.weight` (no k bias).
  - `audio_projection_layer.{linear1,linear2}.{weight,bias}`.
  - `tts.model.*` (20 layers, same leaf names as the LLM but without q/k norms), `tts.emb_text.weight`,
    `tts.emb_code.0.weight`, `tts.model.embed_tokens.weight`,
    `tts.head_code.0.parametrizations.weight.{original0,original1}` (weight-norm parametrisation: needs folding),
    `tts.projector_semantic.linear{1,2}.{weight,bias}`, `tts.projector_spk.linear{1,2}.{weight,bias}`.
- Divisibility against section 3.3/4.3: hidden 4096 and ff 12288 are multiples of 256 (F8 needs no MLP padding; NVFP4
  planes fit); k/v rows 1024 and q/o rows 4096 are multiples of 128. **`vocab_size 151748` is not a multiple of 128**
  (151748 % 128 = 4): an NVFP4_PLANES head would need row padding; F8 rows have no row constraint. SigLIP width 1152 is a
  multiple of 128 but not 256, and its 4304 MLP is not a multiple of 128.
- README front matter: `license: apache-2.0`, `pipeline_tag: any-to-any`, `tags: [...]` (parses with `front_matter`).
- `generation_config.json`: `temperature 0.6, top_k 20, top_p 0.95`.
- Tokenizer: class `MiniCPMOTokenizerFast(Qwen2TokenizerFast)`; `vocab.json` has 151643 entries (ids 0..151642),
  `merges.txt` 134935 merges, 105 added tokens 151643..151747 (total 151748 = `vocab_size`); `<unk>` is id 128244 inside
  the base vocabulary. `eos_token <|im_end|>`, `pad_token <|endoftext|>`, `bos_token <|im_start|>`, `add_bos_token
  false`. The chat template is in `tokenizer_config.json` (4233 chars); there is no `chat_template.jinja`. Non-special
  added tokens (would become USER_DEFINED): `<tool_call>, </tool_call>, <|fim_*|>, <|repo_name|>, <|file_sep|>,
  <tool_response>, </tool_response>, <think>, </think>`.
- `assets/token2wav/`: `flow.pt` (623 MB), `hift.pt`, `campplus.onnx`, `speech_tokenizer_v2_25hz.onnx`, `flow.yaml`
  (CosyVoice2). These are **not safetensors**: the waveform stage of TTS is outside the 1414 tensors. Reading `.pt`
  (pickle) or `.onnx` needs torch / an ONNX parser, neither of which is a basalt dependency. They could only be stored
  whole as opaque sections, or converted by a separate tool.

---------------------------------------------------------------------------------------------------------------------------

## 10. Could not determine

- **Dtypes and shapes of the MiniCPM-o tensors.** The local reference clone holds git-LFS pointers; I did not download
  weights. `torch_dtype: bfloat16` and `total_size / 2 = 9.37 B` values suggest everything is BF16, but
  `audio_config.torch_dtype` says float32. If any module is F32/F16, constraint 9.3(6) applies.
- **The pre-tokenizer regex in MiniCPM-o's `tokenizer.json`** (an LFS pointer locally). From memory, Qwen2/Qwen3
  tokenizers split on `\p{L}+` without `\p{M}`, which is not `QWEN35_HF_SPLIT`; if so `C.tokenizer_kv` refuses it
  (`checkpoint.py:93-95`), and neither `tools/tokenizer.py` nor the engine has that pre-tokenizer. This is unverified and
  must be checked against the real file. Also unverified: whether its normalizer (NFC in Qwen tokenizers) matters;
  `C.tokenizer_kv` does not look at the normalizer.
- Whether `tokenizer.json`'s `added_tokens[*].special` flags equal those in `tokenizer_config.json`.
- What tensor names/forms an eventual C++ `minicpmo` loader will expect (it does not exist).
- Whether upstream wants licence text embedded for checkpoint-route packs (current checkpoint builders embed the name
  only).
- I did not run any C++ test, any GPU path, or the CUDA `fp4q` library; `nvfp4_gptq_cuda.py` was read, not executed.
- `.venv/`, `.pytest_cache/` and `bin/` appeared in the repo root during my run (git-ignored). I did not create them; I
  used the `.venv` interpreter to run tests.
