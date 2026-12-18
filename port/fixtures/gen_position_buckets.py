"""tests/data/minicpmo/position_buckets.tsv: the vision tower's position buckets.

    gen_position_buckets.py > tests/data/minicpmo/position_buckets.tsv

SiglipVisionEmbeddings.forward (modeling_navit_siglip.py of openbmb/MiniCPM-o-4_5) takes the bucket of each patch along a
side of n patches as torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / n), torch.arange(1 / 70, 1.0, 1 / 70), right=True), n
an int32 tensor. torch.arange's values are float32(start + i * step) with the sum in double; a torch whose arange
vectorises (2.16 does) accumulates part of a long range in float32 and lands an ulp away at a few places, which moves a
tie, and which places depends on the run (the output buffer's alignment). The file holds the first rule, the one that is
defined; the script checks that torch's own buckets differ from it in at most a few entries of a side."""
import numpy as np
import torch

boundaries = torch.arange(1 / 70, 1.0, 1 / 70)
assert (boundaries.numpy() == np.array([np.float32(1 / 70 + k * (1 / 70)) for k in range(len(boundaries))])).all()
rows = []
for n in range(1, 129):
    step = float(1 / torch.tensor([n], dtype=torch.int32)[0])            # float32(1 / n), widened
    frac = torch.tensor(np.array([np.float32(0.0 + i * step) for i in range(n)]))
    b = torch.bucketize(frac, boundaries, right=True).tolist()
    theirs = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / torch.tensor([n], dtype=torch.int32)[0]), boundaries, right=True).tolist()
    assert len(theirs) == n and sum(x != y for x, y in zip(b, theirs)) <= 4 and all(abs(x - y) <= 1 for x, y in zip(b, theirs)), n
    rows.append((n, b))
print("# The position-table bucket of each patch along a side of n patches (n, then its n buckets): the count of the edges")
print("# float32(1 / 70 + k / 70) at or below float32(i * float32(1 / n)), the products in double, as torch.bucketize(")
print("# torch.arange(0, 1 - 1e-6, 1 / n), torch.arange(1 / 70, 1.0, 1 / 70), right=True) defines it in")
print("# SiglipVisionEmbeddings.forward of openbmb/MiniCPM-o-4_5 (a torch that vectorises arange moves a tie here and there,")
print("# differently from run to run). Written by port/fixtures/gen_position_buckets.py.")
for n, b in rows:
    print(n, *b, sep="\t")
