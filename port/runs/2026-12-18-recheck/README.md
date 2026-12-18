# Run record: a second machine re-runs the CPU side, 2026-12-18

**What:** everything in the cloud agent's report that needs no checkpoint and no GPU, run again on another machine before
the hand-off was written. **Commit:** `ffd4a2ef`. **Result:** the same as reported. Nothing here touched a GPU.

**Machines:** a Linux arm64 container (`nvidia/cuda:13.4.3-devel-ubuntu24.04`, GCC 13.3, nvcc 13.4, CMake 3.28, no
NVIDIA driver; [port/devbox](../../devbox/)) for the build and the Linux runs; the macOS host (Python 3.13) for the
Python suites.

| Check | Command | Result |
| --- | --- | --- |
| Build | `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=minicpmo -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF -DWERROR=ON`, then `cmake --build` | built to the last step, no error, no warning |
| CPU ctests | `ctest -L cpu -j 8` | 2 failed: `doctor_missing_model_line_test`, `platform_system_test`. Both fail the same way on unmodified upstream in this container ([port/baseline/ctest-cpu.txt](../../baseline/ctest-cpu.txt)). Every `minicpmo_*` CPU test and `pretok_qwen2_test` passed |
| GPU tests registered | `ctest -N -L gpu` | lists `minicpmo_kernels_parity`, `minicpmo_model_ref`, `minicpmo_duplex_session`. Not run: no GPU |
| Converter tests | `python -m unittest discover -s tools/convert -p "test_*.py"` (macOS) | 552 tests OK, 8 skipped, 111 s |
| Server tests, Linux | `python -m pytest serve/tests -n 6 --dist worksteal -q` (container, Python 3.12) | 2,546 passed, 32 skipped, 0 failed, 75 s |
| Server tests, macOS | the same with `-n auto` | 2,540 passed, 27 skipped, 11 failed: all the host's, and exactly the 11 that fail on unmodified upstream on this host ([port/baseline/serve-failed.txt](../../baseline/serve-failed.txt)). 9 start a script from the temporary folder and the host refuses to execute it (`Errno 13`); 1 compares `/var/...` with `/private/var/...`; 1 is `ConfigFile::test_version` |
| Tools tests, Linux | the "Tool tests" line of `.github/workflows/ci.yml` (container, `bin/basalt` built) | 203 passed, 3 skipped, 7 failed: the launcher tests that start `bin/basalt`, which stops for want of an NVIDIA driver (5 in `test_serve_launcher.py`, 2 in `test_bench_flags.py`). The cloud agent reported seven such failures too |
| Tools tests, macOS | the same, no engine built for the host | 184 passed, 29 skipped, 0 failed |
| Lint | `tools/flags/gen.py --check`; `tools/check_file_lines.py`; `check_model_layering.sh`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh` | all exit 0 (the three last in the container: they need bash 4 or newer, and macOS ships 3.2) |

**Odd, with cause:** the Linux server run counts 2,546 passed and 32 skipped where the cloud agent's counts 2,555 and 23.
The difference is nine tests skipped here and run there; no test failed on either. Suspected cause: the machines differ
(arm64 against the cloud's machine, and the packages each had), not the code. Not chased.

**Not re-run:** every check that needs the real checkpoint (the converter on the real weights, the CPU references of the
language model, the vision and the audio modules, the prompt checks, the key rotation check). Those were run once, by the
cloud agent. See [port/VERIFIED.md](../../VERIFIED.md).

**Also found:** a scan of the new C++ for constructs that break on Windows (POSIX headers, `long` file offsets,
`__builtin_*`, `M_PI`, text-mode file opens) found none; files are opened through `platform::open_file_utf8` in binary
mode and seeks use `platform::fseek64`. The server's duplex route writes each unit to a closed file in a temporary
directory and the engine reads the path as the rest of the line, so a temporary path with spaces is safe.
