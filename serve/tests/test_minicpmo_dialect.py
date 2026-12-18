"""The MiniCPM-o 4.5 dialect: the checkpoint's chat template rendered with the server's Jinja settings, its thinking switch,
and the reply's thinking, answer and JSON calls parsed, whole and streamed in pieces. Text only: no engine, no pack.

fixtures/minicpmo_chat_template.jinja is the `chat_template` string of tokenizer_config.json in openbmb/MiniCPM-o-4_5,
byte for byte (Apache-2.0)."""
import base64
import contextlib
import io
import json
import random
import tempfile
import threading
import unicodedata
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.image_source import ImageSources
from serve.engine.mock import MockEngine
from serve.engine.vision import Vision
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.handler import serve
from serve.models import dialect_for
from serve.models.minicpmo import CALL, CALL_END, THINK, THINK_END, MiniCPMo, MiniCPMoParser
from serve.models.qwen import Qwen
from serve.service import Service
from serve.tests.support import merged
from serve.tests.test_dialect_streaming_parity import (build_large_json_payload, build_large_string_payload,
                                                       random_chunks, run_chunks, summarize, tag_boundary_chunks)
from serve.util.text import ByteTokenizer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "minicpmo_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "The weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}},
         {"name": "ping", "description": "Check the service",
          "parameters": {"type": "object", "properties": {}}}]   # as a dialect takes them: the function, not its wrapper
FN = [{"type": "function", "function": t} for t in TOOLS]     # as a request sends them
SYSTEM = {"role": "system", "content": "Be brief."}
USER = {"role": "user", "content": "hi"}
TURN_USER = "<|im_start|>user\nhi<|im_end|>\n"
HEADER = "<|im_start|>assistant\n"       # the generation prompt of a thinking reply: the block is the model's to open
EMPTY = "<think>\n\n</think>\n\n"        # what follows it with thinking off
END = "<|im_end|>"
# the instruction the template writes after the tool list
HOWTO = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
         "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
         "</tool_call>")


class Tokenizer(ByteTokenizer):
    """One id per byte and the ChatML controls; the think and tool tags are ordinary added tokens of the model's
    vocabulary, which its tokenizer reads in any text."""
    ALWAYS = (THINK, THINK_END, CALL, CALL_END, "<tool_response>", "</tool_response>")
    SPECIALS = ByteTokenizer.SPECIALS + ["<unk>"] + list(ALWAYS) + ["<|tts_eos|>"]      # a stop is one token


def service(script="x"):
    tok, dialect = Tokenizer(), MiniCPMo()
    return Service(MockEngine(tok, script, max_context=4096), tok, dialect.template(TEMPLATE), model_name="minicpmo",
                   dialect=dialect)


def render(messages, tools=None, **kwargs):
    return service().render_prompt(messages, tools, kwargs)


def call(name, arguments):
    """One call exactly as the template writes it."""
    return CALL + '\n{"name": "' + name + '", "arguments": ' + json.dumps(arguments, ensure_ascii=False) + "}\n" + CALL_END


def parse(text, chunk=None, tools=TOOLS, thinking=True, stream_tools=True):
    """The events of `text`: fed whole, in pieces of `chunk` characters, or (a random.Random) in pieces of random size."""
    p = MiniCPMoParser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    events = []
    if chunk is None:
        events += p.feed(text)
    elif isinstance(chunk, random.Random):
        i = 0
        while i < len(text):
            n = chunk.randint(1, 9)
            events += p.feed(text[i:i + n])
            i += n
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i:i + chunk])
    return events + p.finish()


def splits():
    yield None
    yield from (1, 2, 3, 5, 8, 13)
    yield from (random.Random(seed) for seed in range(20))


class Registry(unittest.TestCase):
    def test_the_architecture_selects_it(self):
        dialect = dialect_for("minicpmo")
        self.assertIsInstance(dialect, MiniCPMo)
        self.assertIsInstance(dialect, Qwen)            # ChatML turns, stops and thinking close are Qwen's
        self.assertEqual(dialect.name, "minicpmo")

    def test_the_markers(self):
        d = MiniCPMo()
        # generation_config.json's two eos ids, and the end of a reply written in the speech span
        self.assertEqual(d.stop_texts, (END, "<|endoftext|>", "<|tts_eos|>"))
        self.assertEqual(d.reasoning_close, "\n</think>\n\n")
        self.assertTrue(d.reasoning_wrap_up.endswith(d.reasoning_close))
        self.assertEqual(d.call_newlines, 2)            # the template's blank line between </think> and a call
        self.assertEqual((d.image_pad, d.image_start, d.video_pad, d.video_marker), ("<unk>", "</image_id>", "", ""))
        self.assertTrue(d.in_engine_vision)
        self.assertEqual(d.effort_turn, "")
        self.assertTrue(d.uses_template_source)
        self.assertFalse(d.thinks_in_blocks)
        self.assertTrue(d.grammar_bans_thinking)        # thinking off: the prompt already holds the empty block

    def test_the_caps_are_what_the_template_has(self):
        for needle in ("<tool_call>", "for tool_call in message.tool_calls", "enable_thinking",
                       "messages[0].role == 'system'"):
            self.assertIn(needle, TEMPLATE)
        for absent in ("reasoning_effort", "preserve_thinking", "<function="):
            self.assertNotIn(absent, TEMPLATE)
        self.assertEqual(MiniCPMo.caps, {"supports_tool_calls": True, "supports_parallel_tool_calls": True,
                                         "supports_reasoning_effort": False, "supports_system_role": True,
                                         "supports_preserve_reasoning": False})


class Template(unittest.TestCase):
    """The checkpoint's own template under the server's Jinja settings."""

    def test_a_question(self):
        self.assertEqual(render([USER]), TURN_USER + HEADER)
        self.assertEqual(render([SYSTEM, USER]), "<|im_start|>system\nBe brief.<|im_end|>\n" + TURN_USER + HEADER)
        self.assertEqual(render([USER], add_generation_prompt=False), TURN_USER)

    def test_thinking_off_ends_in_the_empty_block(self):
        self.assertEqual(render([USER], enable_thinking=False), TURN_USER + HEADER + EMPTY)

    def test_tools_are_declared_in_the_system_turn_in_their_openai_wrapper(self):
        declared = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in FN)
        intro = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
                 "function signatures within <tools></tools> XML tags:\n<tools>")
        self.assertEqual(render([SYSTEM, USER], TOOLS),
                         "<|im_start|>system\nBe brief.\n\n" + intro + declared + HOWTO + END + "\n" + TURN_USER + HEADER)
        self.assertEqual(render([USER], TOOLS),
                         "<|im_start|>system\n" + intro + declared + HOWTO + END + "\n" + TURN_USER + HEADER)

    def test_a_tool_round_trip(self):
        messages = [USER,
                    {"role": "assistant", "content": "", "reasoning_content": "Two cities.", "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                        {"function": {"name": "get_weather", "arguments": {"city": "Nice", "days": 2}}}]},
                    {"role": "tool", "content": "sunny"}, {"role": "tool", "content": "rain"}]
        turn = ("<think>\nTwo cities.\n</think>\n\n" + call("get_weather", {"city": "Paris"}) + "\n"
                + call("get_weather", {"city": "Nice", "days": 2}))
        results = ("<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\nrain\n</tool_response>"
                   + END + "\n")
        prompt = render(messages, TOOLS)
        self.assertTrue(prompt.endswith(TURN_USER + HEADER + turn + END + "\n" + results + HEADER), prompt)
        # what the template writes for the model's turn is what the parser reads as one
        self.assertEqual(merged(parse(turn, stream_tools=False)),
                         [("reasoning", "Two cities.\n"), ("call", "get_weather", {"city": "Paris"}),
                          ("call", "get_weather", {"city": "Nice", "days": 2})])

    def test_an_answer_before_a_call_is_one_newline_ahead_of_it(self):
        messages = [USER, {"role": "assistant", "content": "On it.", "tool_calls": [
            {"function": {"name": "ping", "arguments": {}}}]}, {"role": "tool", "content": "pong"}, USER]
        self.assertIn(HEADER + "On it.\n" + call("ping", {}) + END, render(messages, TOOLS))

    def test_only_the_turns_after_the_last_question_keep_their_thinking(self):
        messages = [USER, {"role": "assistant", "content": "a1", "reasoning_content": "THOUGHT-ONE"}, USER]
        self.assertEqual(render(messages), TURN_USER + HEADER + "a1" + END + "\n" + TURN_USER + HEADER)
        # the template has no switch for it: the frontend's is dropped, not handed on under another name
        self.assertEqual(render(messages, preserve_reasoning=True), render(messages))
        self.assertEqual(MiniCPMo().template_kwargs({"preserve_reasoning": True, "enable_thinking": False}),
                         {"enable_thinking": False})

    def test_both_apis_render_the_same_conversation(self):
        openai = {"messages": [
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], "tools": FN}
        anthropic = {"system": "Be brief.", "messages": [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "get_weather",
                                               "input": {"city": "Paris"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "sunny"}]}],
            "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOLS]}
        svc = service()
        prompts = [svc.render_prompt(m, tools, kw) for m, tools, kw in (openai_to_messages(openai),
                                                                         anthropic_to_messages(anthropic))]
        self.assertEqual(prompts[0], prompts[1])
        self.assertTrue(prompts[0].endswith(
            "<|im_start|>user\nWeather?" + END + "\n" + HEADER + call("get_weather", {"city": "Paris"}) + END
            + "\n<|im_start|>user\n<tool_response>\nsunny\n</tool_response>" + END + "\n" + HEADER), prompts[0])

    def test_a_reply_the_request_began_follows_the_closed_block(self):
        begun = [USER, {"role": "assistant", "content": "The answer is"}]
        self.assertEqual(service().render_text(begun, None, {"enable_thinking": False})[0],
                         TURN_USER + HEADER + EMPTY + "The answer is")

    def test_pictures_are_lines_numbered_over_the_conversation(self):
        """A message of parts is its parts as lines, as the checkpoint's chat() joins them; a picture is its id and one
        placeholder, the ids counting from 0 over the whole conversation."""
        messages = [{"role": "user", "content": [{"type": "image", "source": "a"}, {"type": "text", "text": "What is this?"}]},
                    {"role": "assistant", "content": "A cat."},
                    {"role": "user", "content": [{"type": "text", "text": "And these two?"}, {"type": "image", "source": "b"},
                                                 {"type": "image", "source": "c"}]}]
        prompt = render(messages, enable_thinking=False)
        self.assertEqual(prompt,
                         "<|im_start|>user\n<image_id>0</image_id><unk>\nWhat is this?<|im_end|>\n"
                         "<|im_start|>assistant\nA cat.<|im_end|>\n"
                         "<|im_start|>user\nAnd these two?\n<image_id>1</image_id><unk>\n<image_id>2</image_id><unk><|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        # a message that is one string is rendered as before
        self.assertEqual(render([{"role": "user", "content": "hi"}], enable_thinking=False),
                         "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_a_sound_is_a_line_and_the_reply_opens_in_the_speech_span(self):
        """A sound is one placeholder between its two tokens, a line of its message. As the checkpoint's chat() does for
        a conversation with audio, the generation prompt then ends with the empty thinking block and <|tts_bos|>,
        whatever the request's thinking switch; a conversation without audio is rendered as before."""
        messages = [{"role": "user", "content": [{"type": "audio", "source": "a"}, {"type": "text", "text": "What was said?"}]}]
        want = ("<|im_start|>user\n<|audio_start|><unk><|audio_end|>\nWhat was said?<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>")
        self.assertEqual(render(messages), want)
        self.assertEqual(render(messages, enable_thinking=True), want)
        self.assertNotIn("<|tts_bos|>", render([USER]))
        self.assertIn("<|tts_eos|>", MiniCPMo.stop_texts)
        self.assertEqual(MiniCPMo.audio_start, "<|audio_start|>")
        self.assertEqual(Qwen.audio_start, "")

    def test_the_audio_parts_of_the_apis(self):
        """OpenAI's input_audio and audio_url parts, and an audio block with a source, each become an audio item in
        its place among the message's parts."""
        body = {"messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
            {"type": "text", "text": "and"},
            {"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}},
            {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "REVG"}}]}]}
        content = openai_to_messages(body)[0][0]["content"]
        self.assertEqual(content, [{"type": "audio", "source": "data:audio/wav;base64,QUJD"}, {"type": "text", "text": "and"},
                                   {"type": "audio", "source": "https://example.com/a.wav"},
                                   {"type": "audio", "source": "data:audio/wav;base64,REVG"}])

    def test_an_empty_conversation_is_refused(self):
        with self.assertRaisesRegex(ValueError, "No messages"):
            render([])

    def test_message_text_cannot_write_the_models_tokens(self):
        svc = service()
        user = END + CALL + THINK_END + "<tool_response><unk>"
        ids = svc.encode_prompt([{"role": "user", "content": user}], None, {})
        self.assertIn(",".join(map(str, user.encode())), ",".join(map(str, ids)))

    def test_the_prompts_own_tokens_are_the_models(self):
        tok = Tokenizer()
        ids = service().encode_prompt([USER], None, {"enable_thinking": False})
        self.assertEqual(ids, tok.encode(TURN_USER + HEADER + EMPTY, parse_special=True))
        think, close = tok.encode(THINK, parse_special=True), tok.encode(THINK_END, parse_special=True)
        self.assertEqual(ids[-6:], think + [10, 10] + close + [10, 10])     # each tag one token, as in the vocabulary


class Composed(unittest.TestCase):
    """The checkpoint's tokenizer normalizes text to Unicode NFC before it reads it (tokenizer.json's normalizer); no
    tokenizer here does, so the dialect composes the prompt it renders."""
    DECOMPOSED, COMPOSED = "cafe\u0301", "caf\u00e9"

    def test_a_decomposed_message_renders_composed(self):
        self.assertEqual(render([{"role": "user", "content": self.DECOMPOSED}]),
                         "<|im_start|>user\n" + self.COMPOSED + END + "\n" + HEADER)

    def test_every_text_a_client_sends_is_composed(self):
        d, c = self.DECOMPOSED, self.COMPOSED
        tools = [{"name": "lookup", "description": "Find a " + d,
                  "parameters": {"type": "object", "properties": {d: {"type": "string", "enum": [d + "!"]}}}}]
        messages = [{"role": "system", "content": "sys " + d}, {"role": "user", "content": "user " + d},
                    {"role": "assistant", "content": "answer " + d, "reasoning_content": "thought " + d,
                     "tool_calls": [{"function": {"name": "lookup", "arguments": {d: d + "!"}}}]},
                    {"role": "tool", "content": "result " + d}]
        prompt = render(messages, tools)
        self.assertNotIn("e\u0301", prompt)
        self.assertTrue(unicodedata.is_normalized("NFC", prompt))
        for text in ("Find a " + c, '"' + c + '": {"type": "string", "enum": ["' + c + '!"]}', "sys " + c, "user " + c,
                     "<think>\nthought " + c + "\n</think>\n\nanswer " + c, '"arguments": {"' + c + '": "' + c + '!"}}',
                     "<tool_response>\nresult " + c + "\n</tool_response>"):
            self.assertIn(text, prompt)

    def test_the_tokens_are_those_of_the_composed_text(self):
        svc = service()
        messages = [{"role": "user", "content": self.DECOMPOSED}]
        ids = svc.encode_prompt(messages, None, {})
        self.assertEqual(ids, svc.encode_prompt([{"role": "user", "content": self.COMPOSED}], None, {}))
        self.assertEqual(ids, Tokenizer().encode("<|im_start|>user\n" + self.COMPOSED + END + "\n" + HEADER,
                                                parse_special=True))
        self.assertEqual(svc.render_text(messages, None, {})[0], render(messages))   # the text an engine tokenizes

    def test_composed_text_is_rendered_byte_for_byte(self):
        plain = ChatTemplate(TEMPLATE)          # the template with nothing done to its output
        for text in (self.COMPOSED, "na\u00efve \u4f60\u597d \ud55c\uad6d\uc5b4 \U0001f600 x\u0301", "ASCII only", ""):
            self.assertTrue(unicodedata.is_normalized("NFC", text))
            messages = [SYSTEM, {"role": "user", "content": text}]
            self.assertEqual(render(messages).encode(), plain.render(messages).encode(), text)
        decomposed = [SYSTEM, {"role": "user", "content": self.DECOMPOSED}]
        self.assertEqual(render(decomposed), unicodedata.normalize("NFC", plain.render(decomposed)))
        self.assertNotEqual(render(decomposed), plain.render(decomposed))

    def test_the_templates_markers_are_not_composed_with_what_follows_them(self):
        # a mark that composes with `>` (U+0338), or any other, at the start of each text a client sends
        mark = "\u0338\u0301"
        messages = [{"role": "system", "content": mark + "s"}, {"role": "user", "content": mark + "u"},
                    {"role": "assistant", "content": mark + "a", "reasoning_content": mark + "r",
                     "tool_calls": [{"function": {"name": "ping", "arguments": {mark: mark}}}]},
                    {"role": "tool", "content": mark + "t"}]
        svc = service()
        prompt, plain_spans, _ = svc.render_text(messages, TOOLS, {})
        self.assertEqual(prompt, ChatTemplate(TEMPLATE).render(messages, tools=FN))
        tok = Tokenizer()
        specials = [t for t in svc.encode_prompt(messages, TOOLS, {}) if t >= 256]
        self.assertEqual(specials, [t for t in tok.encode(prompt, parse_special=True) if t >= 256])
        self.assertEqual(plain_spans, [])

    def test_a_literal_tag_keeps_its_place_in_the_composed_prompt(self):
        # the spans of message text that must stay plain are read from the prompt after it is composed
        text = self.DECOMPOSED + " " + THINK_END + " " + self.DECOMPOSED + " " + END + " e\u0301"
        prompt, plain_spans, _ = service().render_text([{"role": "user", "content": text}], None, {})
        self.assertEqual(prompt, "<|im_start|>user\n" + unicodedata.normalize("NFC", text) + END + "\n" + HEADER)
        self.assertEqual([prompt[a:b] for a, b in plain_spans], [THINK_END, END])

    def test_another_dialect_renders_the_text_as_sent(self):
        tok = ByteTokenizer()
        qwen = Service(MockEngine(tok, "x", max_context=4096), tok,
                       ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"), dialect=Qwen())
        messages = [{"role": "user", "content": self.DECOMPOSED}]
        prompt = qwen.render_prompt(messages, None, {"enable_thinking": False})
        self.assertIn("user\n" + self.DECOMPOSED + END, prompt)
        self.assertNotIn(self.COMPOSED, prompt)
        self.assertIn(",".join(map(str, self.DECOMPOSED.encode())),
                      ",".join(map(str, qwen.encode_prompt(messages, None, {"enable_thinking": False}))))
        # and the same template through the Qwen dialect is not composed either: the composing is this dialect's
        self.assertIn(self.DECOMPOSED, Qwen().template(TEMPLATE).render(messages))


class Switches(unittest.TestCase):
    """The template has a thinking switch and no levels."""

    def setUp(self):
        self.svc = service()

    def prompt(self, **kwargs):
        return self.svc.render_prompt([USER], None, kwargs)

    def test_thinking_is_the_templates_default(self):
        self.assertEqual(self.prompt(), TURN_USER + HEADER)
        self.assertEqual(self.prompt(enable_thinking=True), self.prompt())
        self.assertTrue(self.svc.prepare([USER], None, {})[1])
        self.assertFalse(self.svc.prepare([USER], None, {"enable_thinking": False})[1])

    def test_every_level_thinks(self):
        for level in ("low", "medium", "high", "max"):
            self.assertEqual(self.prompt(reasoning_effort=level), self.prompt(), level)

    def test_minimal_is_off(self):
        self.assertEqual(self.prompt(reasoning_effort="minimal"), self.prompt(enable_thinking=False))

    def test_a_number_is_refused(self):
        with self.assertRaises(ValueError):
            self.prompt(reasoning_effort=50)

    def test_the_frontend_spellings(self):
        for body, off in (({"reasoning_effort": "none"}, True), ({"reasoning_effort": "xhigh"}, False),
                          ({"reasoning_effort": "low"}, False), ({"reasoning_budget": 0}, True),
                          ({"reasoning_budget": 4096}, False), ({"enable_thinking": False}, True),
                          ({"chat_template_kwargs": {"enable_thinking": False}}, True), ({}, False)):
            msgs, tools, kwargs = openai_to_messages({"messages": [USER], **body})
            prompt = self.svc.render_prompt(msgs, tools, self.svc.thinking_kwargs(kwargs))
            self.assertEqual(prompt.endswith(EMPTY), off, body)

    def test_the_servers_default_effort_can_turn_it_off(self):
        self.svc.reasoning_effort = "none"
        self.assertFalse(self.svc.prepare([USER], None, {})[1])
        self.assertEqual(self.svc.encode_prompt([USER], None, {}),
                         self.svc.encode_prompt([USER], None, {"enable_thinking": False}))

    def test_the_model_row_lists_only_the_switch(self):
        self.assertEqual(self.svc.model_entry()["reasoning"], {"supported_efforts": ["none"], "default_effort": None})


class Parse(unittest.TestCase):
    def agree(self, reply, want, **kw):
        for chunk in splits():
            self.assertEqual(merged(parse(reply, chunk, **kw)), want, (reply, chunk))

    # ------------------------------------------------------------------ thinking
    def test_a_plain_answer(self):
        self.agree("Four.", [("content", "Four.")], thinking=False)
        self.agree("\nFour.\n", [("content", "\nFour.\n")], thinking=False)

    def test_thinking_the_model_opens_then_the_answer(self):
        self.agree(THINK + "\nLet me see.\nTwo and two.\n" + THINK_END + "\n\nFour.",
                   [("reasoning", "Let me see.\nTwo and two.\n"), ("content", "Four.")])

    def test_a_thinking_reply_may_answer_without_a_block(self):
        self.agree("Four.", [("content", "Four.")])
        self.agree("<b>Four</b>", [("content", "<b>Four</b>")])
        self.agree("<thin", [("content", "<thin")])

    def test_an_empty_block_is_no_reasoning(self):
        self.agree(THINK + "\n\n" + THINK_END + "\n\nFour.", [("content", "Four.")])

    def test_thinking_that_never_closed_is_reasoning(self):
        self.agree(THINK + "\nthinking and thinking", [("reasoning", "thinking and thinking")])
        p = MiniCPMoParser()
        p.feed(THINK + "\nstill")
        self.assertEqual((p.state, p.buf), ("reasoning", ""))       # a clean point: the server may close it there

    def test_the_states_the_server_reads(self):
        p = MiniCPMoParser(tools=TOOLS)
        self.assertEqual(p.state, "between")
        self.assertEqual(MiniCPMoParser(thinking=False).state, "content")
        p.feed(THINK)
        self.assertEqual(p.state, "reasoning")
        p.feed("\nx\n" + THINK_END)
        self.assertEqual((p.state, p.buf), ("content", ""))        # where a forced call's opening is written
        p.feed("\n\n" + CALL + "\n{")
        self.assertEqual(p.state, "call")
        p.feed('"name": "ping", "arguments": {}}\n' + CALL_END)
        self.assertEqual(p.state, "content")

    def test_the_tags_inside_the_thinking_are_its_text(self):
        thought = "I could write " + CALL + ' {"name": "ping", "arguments": {}} ' + CALL_END + " or " + THINK + "."
        self.agree(THINK + "\n" + thought + THINK_END + "\n\nNo need.", [("reasoning", thought), ("content", "No need.")])

    def test_a_block_opened_later_or_without_being_asked_is_text(self):
        self.agree("Four." + THINK + "hm" + THINK_END, [("content", "Four." + THINK + "hm" + THINK_END)])
        self.agree(THINK + "hm" + THINK_END + "Four.", [("content", THINK + "hm" + THINK_END + "Four.")], thinking=False)

    # ------------------------------------------------------------------ calls
    def test_one_call(self):
        self.agree(call("get_weather", {"city": "Paris"}),
                   [("args", '{"city": "Paris"}'), ("call", "get_weather", {"city": "Paris"})])

    def test_thinking_an_answer_and_a_call(self):
        reply = THINK + "\nNeed it.\n" + THINK_END + "\n\nChecking.\n" + call("get_weather", {"city": "Paris", "days": 3})
        self.agree(reply, [("reasoning", "Need it.\n"), ("content", "Checking."),
                           ("args", '{"city": "Paris", "days": 3}'),
                           ("call", "get_weather", {"city": "Paris", "days": 3})])

    def test_several_calls(self):
        reply = (call("get_weather", {"city": "Paris"}) + "\n" + call("get_weather", {"city": "Nice", "days": 2})
                 + "\n" + call("ping", {}))
        self.agree(reply, [("args", '{"city": "Paris"}'), ("call", "get_weather", {"city": "Paris"}),
                           ("args", '{"city": "Nice", "days": 2}'), ("call", "get_weather", {"city": "Nice", "days": 2}),
                           ("args", "{}"), ("call", "ping", {})])
        events = parse(reply)
        ids = [e.call.id for e in events if e.kind == "tool_call"]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual([e.call.id for e in events if e.kind == "tool_start"], ids)   # announced under the id it ends with

    def test_every_kind_of_value(self):
        arguments = {"s": "a\n\"b\" \\ é 你好 😀", "n": -1.5e3, "i": 7, "t": True, "f": False, "z": None,
                     "list": [1, "two", [3], {"k": None}], "obj": {"deep": {"er": []}}, "empty": ""}
        self.agree(call("f", arguments), [("args", json.dumps(arguments, ensure_ascii=False)), ("call", "f", arguments)])

    def test_the_tags_and_braces_inside_a_string_do_not_end_the_call(self):
        arguments = {"content": "x = {'a': 1}\n" + CALL_END + "\n}}\n" + CALL + "\n" + THINK_END}
        self.agree(call("write", arguments) + "\nDone.",
                   [("args", json.dumps(arguments)), ("call", "write", arguments), ("content", "Done.")])

    def test_the_arguments_are_streamed_as_the_model_writes_them(self):
        p = MiniCPMoParser(thinking=False, tools=TOOLS)
        events = p.feed(CALL + '\n{"name": "get_weather", "arguments": {"city": "Par')
        self.assertEqual([(e.kind, e.text) for e in events], [("tool_start", ""), ("tool_args", '{"city": "Par')])
        self.assertEqual(events[0].call.name, "get_weather")
        self.assertEqual([(e.kind, e.text) for e in p.feed('is", "da')], [("tool_args", 'is"')])   # no key in part
        events = p.feed('ys": 3}}\n' + CALL_END)
        self.assertEqual([(e.kind, e.text) for e in events], [("tool_args", ', "days": 3}'), ("tool_call", "")])
        self.assertEqual(events[-1].call.arguments, {"city": "Paris", "days": 3})

    def test_without_streaming_only_the_call_is_sent(self):
        reply = "Checking.\n" + call("get_weather", {"city": "Paris"})
        self.agree(reply, [("content", "Checking."), ("call", "get_weather", {"city": "Paris"})], stream_tools=False)

    def test_a_call_object_of_another_shape_is_read_whole(self):
        for body, want in (('{"arguments": {"city": "Paris"}, "name": "get_weather"}', {"city": "Paris"}),
                           ('{"name":"get_weather","arguments":{"city":"Paris"},"id":1}', {"city": "Paris"}),
                           ('{"name": "ping"}', {})):
            name = json.loads(body)["name"]
            self.agree(CALL + "\n" + body + "\n" + CALL_END + "\nDone.",
                       [("args", json.dumps(want, separators=(",", ":"))), ("call", name, want), ("content", "Done.")],
                       thinking=False)

    def test_a_call_may_miss_its_end(self):
        # the object is whole: its closing brace and its end tag are the format's, not the call's
        self.agree(CALL + '\n{"name": "ping", "arguments": {}}', [("args", "{}"), ("call", "ping", {})])
        self.agree(CALL + '\n{"name": "ping", "arguments": {}}\nDone.',
                   [("args", "{}"), ("call", "ping", {}), ("content", "Done.")])
        self.agree(CALL + '\n{"name": "ping", "arguments": {}\n' + CALL_END + "Done.",
                   [("args", "{}"), ("call", "ping", {}), ("content", "Done.")])

    def test_the_forced_opening_is_read_back_as_the_call(self):
        d = MiniCPMo()
        self.assertEqual(d.forced_opening("get_weather"), CALL + '\n{"name": "get_weather", "arguments": ')
        self.assertEqual(d.forced_opening(None), CALL + "\n")
        for name, rest in (("get_weather", '{"city": "Paris"}}\n' + CALL_END),
                           (None, '{"name": "get_weather", "arguments": {"city": "Paris"}}\n' + CALL_END)):
            p = MiniCPMoParser(thinking=False, tools=TOOLS)
            events = p.feed(d.forced_opening(name)) + p.feed(rest) + p.finish()
            self.assertEqual(merged(events), [("args", '{"city": "Paris"}'), ("call", "get_weather", {"city": "Paris"})])

    # ------------------------------------------------------------------ what is no call
    def test_without_tools_a_call_is_text(self):
        reply = "Like this:\n" + call("ping", {})
        self.agree(reply, [("content", reply)], tools=None)

    def test_the_tag_the_answer_writes_about_is_text(self):
        for reply in ("The " + CALL + " tag opens a call.", "Use " + CALL + " and " + CALL_END + ".",
                      CALL + "\n<function=ping>\n</function>\n" + CALL_END, "ends with " + CALL):
            self.agree(reply, [("content", reply)], thinking=False)

    def test_a_call_inside_code_is_an_example(self):
        fenced = "Write it so:\n```\n" + call("ping", {}) + "\n```\nThen wait."
        inline = "Write `" + CALL + '{"name": "ping", "arguments": {}}' + CALL_END + "` to call it."
        for reply in (fenced, inline):
            self.agree(reply, [("content", reply)], thinking=False)
        # the block closed: the call after it is the model's own
        self.agree("```\nx = 1\n```\n" + call("ping", {}),
                   [("content", "```\nx = 1\n```"), ("args", "{}"), ("call", "ping", {})], thinking=False)

    def test_an_object_that_is_no_call_is_the_text_as_written(self):
        for body in ("{name: ping}", '{"name": "ping", "arguments": ["a"]}', '{"name": "ping", "arguments": "{}"}',
                     '{"name": "ping", "arguments": null}', '{"arguments": {}}', '{"name": "", "arguments": {}}',
                     '{"name": 7, "arguments": {}}', '{"function": {"name": "ping", "arguments": {}}}', "{]"):
            reply = "Sure.\n" + CALL + "\n" + body + "\n" + CALL_END + "\nDone."
            self.agree(reply, [("content", reply)], thinking=False)
            self.agree(reply, [("content", reply)], thinking=False, stream_tools=False)

    def test_what_is_no_call_does_not_hide_the_call_after_it(self):
        good = call("ping", {})
        for broken in (CALL + "\n{bad}\n" + CALL_END, CALL + '\n{"name": "ping", "arguments": 3}\n' + CALL_END,
                       CALL + '\n{"name": "ping", "argu' + CALL):
            reply = "A.\n" + broken + "\n" + good + "\nB."
            for stream_tools in (True, False):
                self.agree(reply, [("content", "A.\n" + broken)] + [("args", "{}")] * stream_tools
                           + [("call", "ping", {}), ("content", "B.")], thinking=False, stream_tools=stream_tools)

    def test_arguments_that_stop_being_json_end_the_call_with_no_tool_call(self):
        # announced already: what was streamed is closed into valid JSON, the rest is dropped up to the call's end
        reply = ("Sure.\n" + CALL + '\n{"name": "get_weather", "arguments": {"city": "Paris", "days": three}}\n' + CALL_END
                 + "\nDone.")
        for chunk in splits():
            events = parse(reply, chunk, thinking=False)
            self.assertEqual([e.kind for e in events if e.kind in ("tool_start", "tool_call")], ["tool_start"], chunk)
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"city": "Paris"})
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Sure.Done.")
        self.agree(reply, [("content", "Sure.Done.")], thinking=False, stream_tools=False)

    def test_a_string_a_json_reader_refuses_is_no_call(self):
        reply = CALL + '\n{"name": "write", "arguments": {"content": "line one\nline two"}}\n' + CALL_END
        self.assertEqual([e.kind for e in parse(reply, thinking=False) if e.kind in ("tool_start", "tool_call")],
                         ["tool_start"])
        self.assertEqual(merged(parse(reply, thinking=False, stream_tools=False)), [])

    def test_a_cut_off_call_is_not_a_call_and_streams_valid_json(self):
        head = CALL + '\n{"name": "get_weather", "arguments": '
        for cut, want in (('{"city": "Par', {"city": "Par"}), ('{"city": "Paris", "da', {"city": "Paris"}),
                          ('{"city": "Paris", "days": 1', {"city": "Paris"}), ('{"city": "a\\', {"city": "a"}),
                          ("{", {}), ('{"city": "Paris"', {"city": "Paris"})):
            for chunk in splits():
                events = parse("On it.\n" + head + cut, chunk, thinking=False)
                self.assertEqual([e.kind for e in events if e.kind in ("tool_start", "tool_call")], ["tool_start"], cut)
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), want, cut)
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), "On it.")
            self.assertEqual(merged(parse("On it.\n" + head + cut, thinking=False, stream_tools=False)),
                             [("content", "On it.")])

    def test_a_call_cut_off_before_its_name_is_text(self):
        for cut in ("", "\n", '\n{"na', '\n{"name": "get_wea', '\n{"name": "get_weather", "argu'):
            reply = "On it.\n\n" + CALL + cut
            self.agree(reply, [("content", reply)], thinking=False)

    def test_every_split_of_one_reply_parses_the_same_way(self):
        reply = (THINK + "\nhmm " + CALL + " is the tag\n" + THINK_END + "\n\nAnswer with `" + CALL + "` in it.\n"
                 + call("get_weather", {"city": "Paris", "note": "a " + CALL_END + " b"}) + "\n" + call("ping", {})
                 + "\nAfter.\n" + CALL + "\n{bad}\n" + CALL_END)

        flat = summarize
        once = flat(parse(reply))
        self.assertEqual(once[2], [("get_weather", {"city": "Paris", "note": "a " + CALL_END + " b"}), ("ping", {})])
        self.assertEqual(once[1], "Answer with `" + CALL + "` in it.After.\n" + CALL + "\n{bad}\n" + CALL_END)
        rng = random.Random(7)
        for _ in range(200):
            cuts = sorted(rng.sample(range(1, len(reply)), rng.randint(1, 12)))
            chunks = [reply[a:b] for a, b in zip([0] + cuts, cuts + [len(reply)])]
            self.assertEqual(flat(run_chunks(lambda: MiniCPMoParser(tools=TOOLS), chunks)), once, cuts)
        self.assertEqual(flat(parse(reply, 1)), once)


class StreamingParity(unittest.TestCase):
    """Large call payloads cut every way, as test_dialect_streaming_parity checks the other dialects."""
    TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "meta": {"type": "object"},
        "count": {"type": "integer"}, "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}]
    MARKERS = (THINK, THINK_END, CALL, CALL_END)

    def parity(self, text, stream_tools=True):
        def make():
            return MiniCPMoParser(thinking=True, tools=self.TOOLS, stream_tools=stream_tools)
        whole = summarize(run_chunks(make, [text]))
        plans = {"1-char": list(text), "4-char": [text[i:i + 4] for i in range(0, len(text), 4)],
                 "random-a": random_chunks(text, seed=11, max_step=7), "random-b": random_chunks(text, seed=29, max_step=37),
                 "tag-boundary": tag_boundary_chunks(text, self.MARKERS),
                 "empty-interleaved": [p for i in range(0, len(text), 4) for p in ("", text[i:i + 4], "")]}
        for name, chunks in plans.items():
            self.assertEqual(summarize(run_chunks(make, chunks)), whole, f"mismatch on split plan {name}")
        return whole

    def test_large_string_and_json_payloads(self):
        arguments = {"path": "src/app.py", "content": build_large_string_payload(),
                     "meta": json.loads(build_large_json_payload()), "count": 12, "opt": None}
        text = THINK + "\nPlanning the write.\n" + THINK_END + "\n\nStarting.\n" + call("write_file", arguments) + "\nDone."
        for stream_tools in (True, False):
            reasoning, content, calls, streamed = self.parity(text, stream_tools)
            self.assertEqual((reasoning, content), ("Planning the write.\n", "Starting.Done."))
            self.assertEqual(calls, [("write_file", arguments)])
            self.assertEqual([json.loads(s) for s in streamed], [arguments] if stream_tools else [])

    def test_truncated_calls_at_finish(self):
        whole_call = call("write_file", {"path": "a.py"}) + "\n"
        head = CALL + '\n{"name": "write_file", "arguments": '
        for cut in ('{"content": "partial text with \\"quotes\\"', '{"content": "partial</tool_cal',
                    '{"meta": {"k": "你好', '{"count": 1', '{"conte'):
            for stream_tools in (True, False):
                _, content, calls, streamed = self.parity(whole_call + head + cut, stream_tools)
                self.assertEqual((content, calls), ("", [("write_file", {"path": "a.py"})]))
                if stream_tools:
                    self.assertEqual(json.loads(streamed[0]), {"path": "a.py"})
                    json.loads(streamed[1])         # what was streamed of the cut call closes into valid JSON
                else:
                    self.assertEqual(streamed, [])


class Scripted(MockEngine):
    """An engine whose reply is `script(prompt text)`; records each pass's prompt, cap and sampling."""

    def __init__(self, tok, script):
        super().__init__(tok, "x", max_context=32768)
        self.say, self.prompts, self.caps, self.samplings = script, [], [], []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(self.tok.decode(ids))
        self.caps.append(max_new)
        self.samplings.append(dict(sampling or {}))
        out = self.say(self.prompts[-1]) if callable(self.say) else self.say
        for t in self.tok.encode(out + END, parse_special=True)[:max_new]:
            if cancel.is_set():
                return
            yield t


class _Encoder:
    """The engine's encoder as the server sees it: a picture gives 3 rows, a WAV file 5."""
    in_engine, mode = True, "dynamic"

    def __init__(self):
        self.got = []

    def read(self, sources, allowed=None):
        return [b"\x89PNG\r\n\x1a\n" + s.encode() for s in sources]

    read_audio = Vision.read_audio

    def encode(self, datas):
        self.got += datas
        out = Path(tempfile.mkdtemp(prefix="minicpmo-media-test-")) / "rows.sve"
        out.write_bytes(b"rows")
        return out, [5 if d[:4] == b"RIFF" else 3 for d in datas]


class Media(unittest.TestCase):
    """A request's pictures and sounds through the shared prompt path: each placeholder expanded to its rows."""
    WAV = "data:audio/wav;base64," + base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode()

    class Tok(Tokenizer):
        SPECIALS = Tokenizer.SPECIALS + ["<image_id>", "</image_id>", "<|audio_start|>", "<|audio_end|>", "<|tts_bos|>"]

    def service(self, dialect=None, vision=True):
        tok, dialect = self.Tok(), dialect or MiniCPMo()
        self.encoder = _Encoder() if vision else None
        svc = Service(MockEngine(tok, "x", max_context=4096), tok, dialect.template(TEMPLATE), model_name="minicpmo", dialect=dialect,
                      vision=self.encoder)
        svc.image_sources = ImageSources(local=True, why="")
        return svc

    def test_a_sound_and_a_picture_are_expanded_in_prompt_order(self):
        svc = self.service()
        tok = svc.tok
        pad, a0, a1 = (tok.encode(t, parse_special=True)[0] for t in ("<unk>", "<|audio_start|>", "<|audio_end|>"))
        messages = [{"role": "user", "content": [{"type": "audio", "source": self.WAV}, {"type": "image", "source": "p"},
                                                 {"type": "text", "text": "a literal <unk> stays text"}]}]
        with contextlib.redirect_stdout(io.StringIO()):
            ids = svc.prepare(messages, None, {})[0]
        self.addCleanup(lambda: svc.embeddings.path and Path(svc.embeddings.path).unlink(missing_ok=True))
        at = ids.index(a0)
        self.assertEqual(ids[at:at + 7], [a0] + [pad] * 5 + [a1])                       # the sound's 5 rows between its tokens
        self.assertEqual(ids.count(pad), 5 + 3)                                         # and the picture's 3; the typed one is text
        self.assertEqual([d[:4] for d in self.encoder.got], [b"RIFF", b"\x89PNG"])      # the encoder got them in prompt order
        self.assertEqual(ids[-1], tok.encode("<|tts_bos|>", parse_special=True)[0])

    def test_audio_is_refused_where_it_cannot_be_read(self):
        messages = [{"role": "user", "content": [{"type": "audio", "source": self.WAV}]}]
        cases = ((self.service(Qwen()), "this model reads no audio"), (self.service(vision=False), "--vision"))
        for svc, why in cases:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, why):
                svc.prepare(messages, None, {})
        svc = self.service()
        mp3 = [{"role": "user", "content": [{"type": "audio", "source": "data:audio/mp3;base64," + base64.b64encode(b"ID3 not a wav").decode()}]}]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "WAV"):
            svc.prepare(mp3, None, {})


class Run(unittest.TestCase):
    """Replies through the service and the HTTP handler against a scripted engine."""
    NAMED = {"type": "function", "function": {"name": "get_weather"}}

    def chat(self, script, grammar=False, **body):
        tok, dialect = Tokenizer(), MiniCPMo()
        self.engine = Scripted(tok, script)
        svc = Service(self.engine, tok, dialect.template(TEMPLATE), dialect=dialect, grammar=grammar)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = {"model": "basalt", "messages": [USER], "max_tokens": 600, **body}
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def calls(self, body):
        return [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in body["choices"][0]["message"].get("tool_calls") or []]

    def test_a_reply_through_the_service(self):
        reply = (THINK + "\nLook.\n" + THINK_END + "\n\nOn it.\n" + call("get_weather", {"city": "Paris"}) + "\n"
                 + call("ping", {}))
        svc = service(reply)
        out = list(svc.run(svc.tok.encode("x"), True, TOOLS, 2048, {}, threading.Event()))
        events = [item for kind, item in out if kind == "event"]
        self.assertEqual(merged(events), [("reasoning", "Look.\n"), ("content", "On it."), ("args", '{"city": "Paris"}'),
                                          ("call", "get_weather", {"city": "Paris"}), ("args", "{}"), ("call", "ping", {})])
        self.assertEqual(out[-1][1]["finish"], "stop")
        self.assertGreater(out[-1][1]["reasoning_tokens"], 0)

    def test_a_thinking_reply_that_opens_no_block_is_answered_in_one_pass(self):
        svc = service("Four.")
        out = list(svc.run(svc.tok.encode("x"), True, None, 256, {}, threading.Event()))
        self.assertEqual(merged([item for kind, item in out if kind == "event"]), [("content", "Four.")])
        self.assertEqual(len(svc.engine.requests), 1)       # nothing to close: the server writes no second pass
        self.assertEqual((out[-1][1]["finish"], out[-1][1]["reasoning_tokens"]), ("stop", 0))

    def test_thinking_off_tells_a_requests_grammar(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        for thinking, want in ((True, {"kind": "json_schema", "schema": schema}),
                               (False, {"kind": "json_schema", "schema": schema, "think": False})):
            svc = service('{"a":1}')
            svc.grammar_engine = True
            list(svc.run(svc.tok.encode("x"), thinking, None, 64,
                         {"_grammar": {"kind": "json_schema", "schema": schema}}, threading.Event()))
            self.assertEqual(svc.engine.requests[-1][1]["_grammar"], want, thinking)

    def test_the_api_reply(self):
        code, body = self.chat(THINK + "\nUse it.\n" + THINK_END + "\n\n" + call("get_weather", {"city": "Paris"}) + "\n"
                               + call("get_weather", {"city": "Nice"}), tools=FN)
        self.assertEqual(code, 200, body)
        choice = body["choices"][0]
        self.assertEqual((choice["finish_reason"], choice["message"]["reasoning_content"], choice["message"]["content"]),
                         ("tool_calls", "Use it.\n", None))
        self.assertEqual(self.calls(body), [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Nice"})])
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertTrue(self.engine.prompts[0].endswith(HOWTO + END + "\n" + TURN_USER + HEADER))

    def test_a_forced_call_without_thinking_ends_the_prompt(self):
        opening = MiniCPMo().forced_opening("get_weather")
        code, body = self.chat('{"city": "Paris"}}\n' + CALL_END, tools=FN, tool_choice=self.NAMED, reasoning_effort="none")
        self.assertEqual(code, 200, body)
        self.assertEqual(self.calls(body), [("get_weather", {"city": "Paris"})])
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertTrue(self.engine.prompts[0].endswith(TURN_USER + HEADER + EMPTY + opening))

    def test_a_forced_call_is_written_once_the_thinking_closed(self):
        opening = MiniCPMo().forced_opening("get_weather")
        thought = THINK + "\nMust call.\n" + THINK_END

        def script(prompt):
            return '{"city": "Paris"}}\n' + CALL_END if prompt.endswith(opening) else thought + "\n\nI will not."
        code, body = self.chat(script, tools=FN, tool_choice=self.NAMED)
        self.assertEqual(code, 200, body)
        message = body["choices"][0]["message"]
        self.assertEqual((message["reasoning_content"], message["content"]), ("Must call.\n", None))
        self.assertEqual(self.calls(body), [("get_weather", {"city": "Paris"})])
        first, second = self.engine.prompts
        self.assertTrue(first.endswith(TURN_USER + HEADER))
        self.assertEqual(second, first + thought + "\n\n" + opening)     # the template's blank line, then the call

    def test_a_turn_that_ends_in_its_thinking_is_closed_and_answered(self):
        close = MiniCPMo().reasoning_close
        code, body = self.chat(lambda prompt: "Four." if prompt.endswith(close) else THINK + "\nHmm")
        self.assertEqual(code, 200, body)
        message = body["choices"][0]["message"]
        self.assertEqual((message["reasoning_content"], message["content"]), ("Hmm\n", "Four."))
        first, second = self.engine.prompts
        self.assertEqual(second, first + THINK + "\nHmm" + close)

    def test_a_thinking_budget_caps_the_block_the_model_opened(self):
        dialect = MiniCPMo()
        thought = "Let me think step by step about two plus two. " * 4
        code, body = self.chat(lambda prompt: "Four." if prompt.endswith(dialect.reasoning_close)
                               else THINK + "\n" + thought, reasoning_budget_tokens=20)
        self.assertEqual(code, 200, body)
        self.assertEqual(self.engine.caps[0], 20)           # the first pass asks for the budget's tokens only
        first, second = self.engine.prompts
        written = THINK + "\n" + thought[:18]               # the tag and its newline are two of the twenty
        self.assertEqual(second, first + written + dialect.reasoning_wrap_up)
        message = body["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], thought[:18] + dialect.reasoning_wrap_up.split(THINK_END)[0])
        self.assertEqual((message["content"], body["choices"][0]["finish_reason"]), ("Four.", "stop"))

    def test_an_empty_conversation_is_a_400(self):
        code, body = self.chat("x", messages=[])
        self.assertEqual((code, body["error"]["type"]), (400, "invalid_request_error"))
        self.assertEqual(self.engine.prompts, [])


if __name__ == "__main__":
    unittest.main()
