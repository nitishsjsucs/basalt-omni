"""The MiniCPM-o 4.5 dialect: the pack's own Jinja chat template (ChatML, as the Qwen3 language model it is built on
writes it), `<think>` reasoning the model opens itself, and calls written as JSON:

    <|im_start|>assistant
    <think>
    REASONING
    </think>

    ANSWER
    <tool_call>
    {"name": NAME, "arguments": {...}}
    </tool_call><|im_end|>

The template has one thinking switch, `enable_thinking`, and no levels. Switched off, its generation prompt ends with
the empty block `<think>\\n\\n</think>\\n\\n`; otherwise it ends with the reply's header alone and the block is the
model's to open, so a thinking reply starts "between": `<think>` first is its thinking, anything else its answer. A tool
result comes back as a user turn of `<tool_response>` blocks. The turn tokens, the stops, the thinking's close and the
tools' OpenAI wrapper are the shared Qwen dialect's; the calls' form and where the thinking opens are this model's,
and so is the Unicode NFC its tokenizer reads text in, which the rendered prompt is given here.

A picture is a line of its message, `<image_id>N</image_id>` and one `<unk>` placeholder, N counting the conversation's
pictures from 0 as the checkpoint's `chat()` numbers them. The engine's encoder gives the picture's whole block of rows
(the overview and the slices, each between its wrapper tokens' own rows), and the server expands the placeholder to it.

A sound (a WAV file) is a line too: `<|audio_start|>`, one placeholder the server expands to the encoder's rows (10 a
second), `<|audio_end|>`. As the checkpoint's `chat()` does for a conversation that holds audio, the reply then opens
with `<|tts_bos|>` behind an empty thinking block (the template's `use_tts_template`) and ends at `<|tts_eos|>`.
"""
from __future__ import annotations

import json
import re
import unicodedata

from serve import frontend
from serve.frontend import CALL_END, CALL_START as CALL, THINK_END, Event, ToolCall
from serve.models.minicpmo_duplex import Duplex
from serve.models.qwen import Qwen, _Renderer as QwenRenderer

THINK = "<think>"
IMAGE_ID, IMAGE_ID_END, PAD = "<image_id>", "</image_id>", "<unk>"
AUDIO_START, AUDIO_END, TTS_END = "<|audio_start|>", "<|audio_end|>", "<|tts_eos|>"
# A call's opening as the template writes it: the name, then the arguments' object. Read as it arrives, it announces
# the call and its arguments are streamed; a call object of another shape is read whole at its end.
_HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"arguments"\s*:\s*(?=\{)')
_MEMBER = '{"":""'                    # an object open after its first member, as a call's is after its arguments


class _Code(frontend.CodeTracker):
    """The answer's text as it went out, read for code: a call tag inside a fence or inline code is an example."""

    def __init__(self):
        self._reset_track()

    def saw(self, text: str) -> str:
        return self._track(text)

    def quotes(self, text: str) -> bool:
        """Whether the answer, going on with `text`, is inside code where that text ends."""
        snap = self._snap()
        self._track(text)
        inside = self._in_code()
        self._restore(snap)
        return inside


class MiniCPMoParser:
    """Incremental parser of the model's text. `state` is "between" (a thinking reply before its first text),
    "reasoning", "content" or "call"; text is held back while it may still be the start of a marker. A call is its
    opening tag and a JSON object behind it; the tag with anything else behind it, in code, or in a request that offers
    no tools is text. The arguments are streamed as the model writes them, up to where they close into valid JSON. A
    call object that is no call (not JSON, no name, arguments that are no object) is the answer's text as written; one
    whose arguments stop being JSON after they were announced is closed with no "tool_call" and dropped up to its end."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "between" if thinking else "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.calls = bool(tools)        # no tools offered (none in the request, or tool_choice "none"): no calls
        self.lead = False               # the newlines that come next are the format's: after <think>, </think>, a call
        self.code = _Code()
        self._new_call("")

    def _new_call(self, gap: str) -> None:
        self.sub = "body"               # inside a call: body | rest | tail | skip
        self.gap = gap                  # the newlines dropped ahead of its tag: text again if it turns out to be no call
        self.parts: list[str] = []      # the call's text after its tag; once it is announced, its arguments' text
        self.whole = frontend.JsonPrefix()   # the call's object until it is announced: where it ends, or that it is no JSON
        self.headless = False           # the object does not open as the template writes one: read whole at its end
        self.call: ToolCall | None = None    # the call once announced (its name read, its arguments' object open)
        self.json = frontend.JsonPrefix()    # what is read after that: its arguments, then the rest of its object
        self.unsent, self.sent = "", 0  # the text read past the last point `json` can be closed at, and that point

    # ------------------------------------------------------------------ text outside a call
    def _unlead(self) -> bool:
        """Drop the format's newlines at the start of the buffer; False while nothing else has arrived."""
        if self.lead:
            self.buf = self.buf.lstrip("\n")
            self.lead = not self.buf
        return bool(self.buf)

    def _say(self, out: list, text: str) -> None:
        if text:
            out.append(Event("content", self.code.saw(text)))

    def _between(self) -> bool:
        if self.buf.startswith(THINK):
            self.buf, self.state, self.lead = self.buf[len(THINK):], "reasoning", True
        elif THINK.startswith(self.buf):
            return False                # nothing yet, or the tag still arriving
        else:
            self.state = "content"      # the model answers without thinking
        return True

    def _reasoning(self, out: list) -> bool:
        if not self._unlead():
            return False
        end = self.buf.find(THINK_END)
        upto = end if end >= 0 else len(self.buf) - frontend.hold_back(self.buf, (THINK_END,))
        if upto:
            out.append(Event("reasoning", self.buf[:upto]))
        if end < 0:
            self.buf = self.buf[upto:]
            return False
        self.buf, self.state, self.lead = self.buf[end + len(THINK_END):], "content", True
        return True

    def _content(self, out: list) -> bool:
        if not self._unlead():
            return False
        buf = self.buf
        if not self.calls:
            self._say(out, buf)
            self.buf = ""
            return False
        at = buf.find(CALL)
        if at < 0:
            # a tag still arriving waits, and the newlines before it too: the format puts one ahead of a call
            upto = len(buf[:len(buf) - frontend.hold_back(buf, (CALL,))].rstrip("\n"))
            self._say(out, buf[:upto])
            self.buf = buf[upto:]
            return False
        body = buf[at + len(CALL):].lstrip()
        quoted = self.code.quotes(buf[:at])
        if not body and not quoted:
            return False                # what the tag opens has not arrived
        if quoted or body[0] != "{":    # an example in code, or the tag the answer writes about: text
            self._say(out, buf[:at + len(CALL)])
            self.buf = buf[at + len(CALL):]
            return True
        text = buf[:at].rstrip("\n")
        self._say(out, text)
        self.buf, self.state = buf[at + len(CALL):], "call"
        self._new_call(buf[len(text):at])
        return True

    # ------------------------------------------------------------------ a call: its object, then its end tag
    def _body(self, out: list) -> bool:
        new, self.buf = self.buf, ""
        if self.call is not None:
            return self._args(out, new)
        self.parts.append(new)
        self.whole.feed(new)
        state = self.whole.state
        if not self.headless and (len(self.whole.stack) > 1 or state in ("end", "bad")):
            # the first value inside the object has opened, or the object is over: its opening is all here
            raw = "".join(self.parts)
            m = _HEAD.match(raw)
            try:
                name = json.loads(m.group(1)) if m else ""
            except ValueError:
                name = ""
            if name:
                self.call, self.parts = ToolCall(name=name, arguments={}), []
                if self.stream_tools:
                    out.append(Event("tool_start", call=self.call))
                return self._args(out, raw[m.end():])
            self.headless = True
        if state == "end":
            return self._whole(out)
        if state == "bad":              # no JSON object: the tag and what could still be one are the answer's text
            self._unread(out, self.whole.safe)
            return True
        return False

    def _unread(self, out: list, upto: int) -> None:
        """The call's tag and its text up to `upto` are the answer's text after all; the answer goes on behind them."""
        raw = "".join(self.parts)
        self._say(out, self.gap + CALL + raw[:upto])
        self.buf, self.state = raw[upto:], "content"

    def _read(self, new: str) -> str:
        """Feed `new` to the JSON being read: the text that is now part of what closes into valid JSON. What was read
        past that point stays in `unsent`."""
        self.json.feed(new)
        self.unsent += new
        n = self.json.safe - self.sent
        ready, self.unsent, self.sent = self.unsent[:n], self.unsent[n:], self.json.safe
        return ready

    def _args(self, out: list, new: str) -> bool:
        """The announced call's arguments go on with `new`, streamed up to where they close into valid JSON. At their
        end the call is whole; arguments that stop being JSON end it with no "tool_call"."""
        ready = self._read(new)
        if ready:
            self.parts.append(ready)
            if self.stream_tools:
                out.append(Event("tool_args", ready, call=self.call))
        state = self.json.state
        if state not in ("end", "bad"):
            return False
        self.buf, self.unsent = self.unsent, ""         # read past the arguments, or past where they could be closed
        if state == "bad":
            if self.stream_tools and self.json.closer:
                out.append(Event("tool_args", self.json.closer, call=self.call))
            self.sub = "skip"
            return True
        try:
            arguments = json.loads("".join(self.parts))
        except ValueError:              # text a JSON reader refuses (a raw control character in a string): no call
            arguments = None
        if isinstance(arguments, dict):
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=arguments, id=self.call.id)))
        # the rest of the call's object is read as what follows an object's first member
        self.json, self.sent, self.sub = frontend.JsonPrefix(), len(_MEMBER), "rest"
        self.json.feed(_MEMBER)
        return True

    def _rest(self) -> bool:
        """After the arguments: the call's object to its closing brace, or to where it stops being one."""
        new, self.buf = self.buf, ""
        self._read(new)
        if self.json.state not in ("end", "bad"):
            return False
        self.buf, self.unsent, self.sub = self.unsent, "", "tail"
        return True

    def _whole(self, out: list) -> bool:
        """A call object that did not open as the template writes one, now whole: a call when it names a function and
        its arguments, if it has any, are an object; else the answer's text."""
        raw, end = "".join(self.parts), self.whole.safe
        try:
            obj = json.loads(raw[:end])
        except ValueError:
            obj = None
        name = obj.get("name") if isinstance(obj, dict) else None
        arguments = obj.get("arguments", {}) if isinstance(obj, dict) else None
        if not (isinstance(name, str) and name and isinstance(arguments, dict)):
            self._unread(out, end)
            return True
        self.buf = raw[end:]
        call = ToolCall(name=name, arguments=arguments)
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", json.dumps(arguments, ensure_ascii=False, separators=(",", ":")), call=call))
        out.append(Event("tool_call", call=call))
        self.sub = "tail"
        return True

    def _tail(self) -> bool:
        """After the call's object: its end tag and the whitespace around it are the format's. A call the model did not
        close is over where its object ended."""
        self.buf = self.buf.lstrip()
        if self.buf.startswith(CALL_END):
            self.buf = self.buf[len(CALL_END):]
        elif CALL_END.startswith(self.buf):
            return False                # nothing yet, or the tag still arriving
        self.state, self.lead, self.code = "content", True, _Code()
        return True

    def _skip(self) -> bool:
        """The rest of a call whose arguments stopped being JSON, up to its end tag."""
        end = self.buf.find(CALL_END)
        if end < 0:
            self.buf = self.buf[len(self.buf) - frontend.hold_back(self.buf, (CALL_END,)):]
            return False
        self.buf, self.state, self.lead, self.code = self.buf[end + len(CALL_END):], "content", True, _Code()
        return True

    # ------------------------------------------------------------------ interface
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "between":
                more = self._between()
            elif self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "content":
                more = self._content(out)
            elif self.sub == "body":
                more = self._body(out)
            elif self.sub == "rest":
                more = self._rest()
            elif self.sub == "tail":
                more = self._tail()
            else:
                more = self._skip()
            if not more:
                return out

    def finish(self) -> list[Event]:
        """End of generation: flush what is held. A call cut off inside its arguments gets no "tool_call", and what was
        streamed of them is closed into valid JSON; one cut off before it was announced is text, as is text that was
        only the start of a marker."""
        out: list[Event] = []
        if self.state != "call":
            if self.buf:
                out.append(Event("reasoning" if self.state == "reasoning" else "content", self.buf))
        elif self.sub == "body" and self.call is None:
            self._say(out, self.gap + CALL + "".join(self.parts))
        elif self.sub == "body" and self.stream_tools and self.json.closer:
            out.append(Event("tool_args", self.json.closer, call=self.call))
        self.buf = ""
        return out


class _Renderer(QwenRenderer):
    """The pack's template, with two things done for it.
    It reads the conversation's first message unasked: an empty conversation is refused in the words the bundled Qwen
    template refuses it with.
    The model's tokenizer composes text (Unicode NFC) before it reads it, and neither the server's tokenizer nor the
    engine's normalizes, so the rendered prompt is composed here, before it is tokenized. The template's own markers
    stay as written: they are ASCII, and what a client wrote follows a newline, a quote or a space, none of which
    composes with a mark after it. The marks that stand for literal tags in message text are private-use characters,
    which compose with nothing, so the spans read back from them are those of the composed prompt."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if not messages:
            raise frontend.TemplateRequestError("No messages provided.")
        if _has_audio(messages):        # chat(): a conversation with audio is answered in the speech span, unthinking
            kwargs = dict(kwargs, use_tts_template=True, enable_thinking=False)
        prompt = super().render(_lines(messages), tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        return unicodedata.normalize("NFC", prompt)


def _has_audio(messages) -> bool:
    return any(item.get("type") == "audio" for m in messages if isinstance(m.get("content"), list) for item in m["content"])


def _lines(messages):
    """The template takes a message's content as one string. A message of parts becomes its parts as lines, the way the
    checkpoint's chat() joins them, a picture as its id and one placeholder, a sound as one placeholder between its
    two tokens; the pictures count from 0 over the conversation."""
    out, n = [], 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            lines = []
            for item in content:
                if item.get("type") == "image":
                    lines.append(f"{IMAGE_ID}{n}{IMAGE_ID_END}{PAD}")
                    n += 1
                elif item.get("type") == "audio":
                    lines.append(f"{AUDIO_START}{PAD}{AUDIO_END}")
                elif item.get("type") == "text":
                    lines.append(item.get("text") or "")
            m = dict(m, content="\n".join(lines))
        out.append(m)
    return out


class MiniCPMo(Qwen):
    """MiniCPM-o 4.5 (`MiniCPM-o-4.5`), text chat: Qwen's ChatML turns, stops and thinking close, with the calls as
    JSON objects and the thinking block opened by the model."""
    name = "minicpmo"
    effort_turn = ""                    # the template has no effort levels and the model was taught no effort line
    image_pad = PAD                     # the pad of every embedding row, image or audio
    image_start = IMAGE_ID_END          # a picture's placeholder follows its id; <unk> elsewhere is a message's text
    in_engine_vision = True             # the engine's encoder cuts the picture as the checkpoint's processor does: no sidecar
    audio_start = AUDIO_START           # a sound's placeholder follows it; the engine's encoder reads the WAV file
    stop_texts = Qwen.stop_texts + (TTS_END,)   # the end of a reply written in the speech span
    duplex = Duplex()                   # GET /v1/duplex: the model's realtime session (serve/duplex.py)
    video_pad = ""                      # the model has no video pad
    video_marker = ""
    # the pack's template: tools and several calls per turn, a leading system turn, and a thinking switch with no
    # levels. It keeps the thinking of the turns after the last question and drops the rest, with no switch for it.
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def template_kwargs(self, kwargs):
        """The template's one switch, `enable_thinking`, as the request set it: a request that sets none renders the
        template's own default, thinking on. It has no levels, so every level a client names thinks (`none`, and
        `minimal` with it, are the switch), and it has no switch for earlier turns' thinking."""
        out = dict(kwargs)
        out.pop("reasoning_effort", None)
        out.pop("preserve_reasoning", None)
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MiniCPMoParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def forced_opening(self, name):
        # the template's own form, which the engine's tool grammar replays and the parser reads as the model's text
        return CALL + "\n" + ('{"name": ' + json.dumps(name, ensure_ascii=False) + ', "arguments": ' if name else "")
