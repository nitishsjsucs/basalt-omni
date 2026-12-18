// src/models/minicpmo/vision/plan.hpp - MiniCPM-o image input: how a picture is cut, and the block of rows it becomes.
//
// The checkpoint's processor reads a picture as an overview (the whole picture resized to about 448 x 448 of area, each
// side a multiple of the 14-pixel patch) and, when the picture is larger than that, a grid of slices cut from a second
// resize of it, at most `max_slices` of them. The overview and each slice give 64 rows of embeddings in the text model's
// width, whatever their size. In the prompt they stand as
//   <image> 64 rows </image>  then, a slice row a line:  <slice> 64 rows </slice> ... (newline) <slice> ...
// and the session hands the engine that whole block as rows: the wrapper tokens' own embedding rows around each 64.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::minicpmo {

constexpr int kPatch = 14;           ///< the vision tower's patch, in pixels
constexpr int kScale = 448;          ///< the side of the area a picture or a slice is read at
constexpr int kImageRows = 64;       ///< embedding rows of an overview or a slice: the resampler's queries
constexpr int kMaxSlices = 9;        ///< the checkpoint's chat default (preprocessor_config.json max_slice_nums)

/// A picture as the encoder reads it.
struct ImagePlan {
    int ow = 0, oh = 0;              ///< the overview's size
    int cols = 0, rows = 0;          ///< slices across and down (0, 0: the overview alone)
    int rw = 0, rh = 0;              ///< the size the picture is resized to before it is cut: cols x rows slices
    int slices() const { return cols * rows; }
    int slice_w() const { return cols ? rw / cols : 0; }
    int slice_h() const { return rows ? rh / rows : 0; }
    int pictures() const { return 1 + slices(); }      ///< what the tower runs: the overview, then the slices in raster order
    /// The block's rows: each picture's 64 between its two wrappers, a newline after every slice row but the last.
    int block_rows() const { return pictures() * (kImageRows + 2) + (rows > 1 ? rows - 1 : 0); }
};

/// The plan of a w x h picture cut in at most `max_slices` slices: the processor's get_sliced_grid, find_best_resize and
/// get_refine_size, in double with Python's rounding (round half to even, int() toward zero). False with `err` for an
/// empty picture.
bool plan_image(int w, int h, int max_slices, ImagePlan& p, std::string& err);

/// What stands at each row of the block.
enum class BlockRow : int { ImageOpen, ImageClose, SliceOpen, SliceClose, Newline, Picture };
struct BlockItem {
    BlockRow kind = BlockRow::Picture;
    int picture = 0;                 ///< Picture: which (0 the overview, then the slices in raster order); its 64 rows follow
};
/// The block in order: a wrapper or a newline is one row, a Picture item kImageRows rows.
std::vector<BlockItem> block_layout(const ImagePlan& p);

}  // namespace basalt::models::minicpmo
