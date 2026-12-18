// src/models/minicpmo/duplex.hpp - the rules of MiniCPM-o's full-duplex session, as the checkpoint's MiniCPMODuplex and
// its StreamDecoder run them: how a token is drawn, and what a one-second unit writes once its input is read.
//
// A unit's first token is the decision: <|listen|> ends the unit in silence, anything else is speech (normally <|speak|>,
// then text). A terminator (<|listen|>, <|chunk_eos|>, <|chunk_tts_eos|>) is read back and ends the unit; at the budget
// <|chunk_eos|> is forced; mid-turn a drawn <|listen|> becomes <|tts_bos|>; <|turn_eos|> ends the turn; </unit> closes.
// Nothing here touches the card: the session reads tokens and hands back rows of logits through DuplexFeed.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::minicpmo {

/// The session's tokens (the pack's minicpmo.duplex.* ids).
struct DuplexIds {
    int unit_open = -1, unit_close = -1, listen = -1, speak = -1, chunk_eos = -1, turn_eos = -1, chunk_tts_eos = -1, tts_bos = -1;
    bool all() const {
        return unit_open >= 0 && unit_close >= 0 && listen >= 0 && speak >= 0 && chunk_eos >= 0 && turn_eos >= 0 && chunk_tts_eos >= 0 &&
               tts_bos >= 0;
    }
};

/// The pack's minicpmo.duplex.forbidden_tokens: ascending ranges, "first-last" or one id, a space between. False for
/// text that is not that or names an id outside the vocabulary.
bool parse_token_ranges(const std::string& text, int n_vocab, std::vector<int>& ids);

/// The checkpoint's defaults (_default_duplex_params).
struct DuplexSettings {
    float temperature = 0.7f, top_p = 0.8f, repetition = 1.05f;
    int top_k = 100;
    int window = 512;      ///< drawn tokens the repetition penalty looks back over
    int budget = 20;       ///< a unit's steps: budget - 1 draws, then <|chunk_eos|> is forced
};

/// StreamDecoder.decode: two draws a token. The first, from the row's own distribution, only asks whether the token is
/// <|chunk_eos|>. The second forbids <|chunk_eos|> and the `forbidden` ids, divides the logit of every token drawn among
/// the last `window` by the penalty (whatever its sign, as the checkpoint does), applies the temperature, keeps the top-k
/// logits and of those the nucleus (every token up to and including the first that takes the cumulative probability past
/// top-p), and draws from what is left. A draw takes a uniform number in [0, 1) and walks the distribution in token order.
class DuplexSampler {
public:
    DuplexSampler(int chunk_eos, std::vector<int> forbidden, DuplexSettings s);
    /// The second draw's distribution of a row [n]: (token, probability), in token order.
    std::vector<std::pair<int, double>> filtered(const float* logits, int n) const;
    /// One token of the row from two uniform numbers; a token of the second draw is recorded for the penalty.
    int draw(const float* logits, int n, double u1, double u2);
    const std::vector<int>& drawn() const { return drawn_; }
    const DuplexSettings& settings() const { return s_; }

private:
    int chunk_eos_;
    std::vector<int> forbidden_;
    DuplexSettings s_;
    std::vector<int> drawn_;
};

/// What the session does for a unit: reads one token at the conversation's end and gives the row of logits after it.
struct DuplexFeed {
    virtual ~DuplexFeed() = default;
    /// False with `err` when the read fails. `logits` ([n], valid until the next call) is not asked for a forced token.
    virtual bool feed(int token, bool want_logits, const float*& logits, std::string& err) = 0;
};

/// A unit's written part.
struct DuplexUnit {
    std::vector<int> read;       ///< every token read back into the conversation, in order, </unit> last
    std::vector<int> text;       ///< the unit's tokens to show: what was drawn, <|speak|> and the terminator aside
    std::vector<int> spoken;     ///< the tokens whose final-norm states condition the speech: every step's but the first
    std::vector<float> hidden;   ///< [spoken][n_embd]: those states, each at its token's own position, when the session keeps them
    bool listen = false;         ///< the unit ended on <|listen|>
    bool end_of_turn = false;    ///< its last spoken token was <|turn_eos|>
};

/// One read of a unit's input.
struct DuplexRead {
    enum class Kind { Token, Picture, Audio, Text };
    Kind kind = Kind::Token;
    int token = -1;         ///< Token: its id
    int index = 0;          ///< Picture: which of the unit's pictures
    bool decide = false;    ///< the logits after this read are the ones the unit's write starts from
};

/// What a unit reads, in order, as MiniCPMODuplex.streaming_prefill feeds it: <unit>, each picture between its tokens
/// (`image_ids`: <image>, </image>, <slice>, </slice>; `slices`: per picture, whether it is a slice), the sound's rows,
/// the text. One read decides: the sound when the unit has any, else the last picture's closing token, else the text.
std::vector<DuplexRead> duplex_reads(int unit_open, const int image_ids[4], const std::vector<bool>& slices, bool sound, bool text);

/// The session's window, the checkpoint's "basic" mode (StreamDecoder.enforce_window): the positions a session holds are
/// its protected prefix, then its units in order. When a unit's end leaves more than `high` positions, the oldest units go
/// until at most `low` are left; the prefix never goes. The units that go are the first after the prefix, so they are one
/// range of positions.
class DuplexWindow {
public:
    DuplexWindow(int64_t high, int64_t low) : high_(high), low_(low) {}
    /// The session starts over with a prefix of `positions`.
    void open(int64_t positions) {
        prefix_ = positions;
        units_.clear();
    }
    /// A unit of `positions` ended. The range to drop now, first and count (count 0: none).
    std::pair<int64_t, int64_t> unit(int64_t positions);
    /// Before a unit of at most `need` positions is read into a context of `limit`: the range to drop so that it fits
    /// (count 0: it fits as the session stands, or no unit is left to drop).
    std::pair<int64_t, int64_t> room(int64_t need, int64_t limit);
    int64_t length() const;
    int64_t prefix() const { return prefix_; }
    size_t units() const { return units_.size(); }

private:
    int64_t high_, low_, prefix_ = 0;
    std::vector<int64_t> units_;
};

/// The session's rules across units: whether a turn is open.
class DuplexDriver {
public:
    DuplexDriver(DuplexIds ids, DuplexSampler sampler, int n_vocab);
    /// The unit's write, from `pending`, the logits after the last row the unit read. `uniform`: two numbers in [0, 1) a draw,
    /// in order. False with `err` when a read fails or the numbers run out.
    bool write_unit(const float* pending, DuplexFeed& feed, const std::vector<double>& uniform, size_t& used, DuplexUnit& out,
                    std::string& err);
    bool turn_ended() const { return turn_ended_; }
    const DuplexSampler& sampler() const { return sampler_; }

private:
    DuplexIds ids_;
    DuplexSampler sampler_;
    int n_vocab_;
    bool turn_ended_ = true;     ///< no turn is open: a drawn <|listen|> stands
};

}  // namespace basalt::models::minicpmo
