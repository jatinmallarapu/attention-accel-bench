# References and attribution

The educational online-softmax kernel follows the method explained in the official [Triton fused-attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html). The row-wise norm kernel follows the general reduction/fusion pattern of the [Triton layer-normalization tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html). This implementation adds explicit input contracts, GQA mapping, ragged-length tests and benchmark provenance. No claim is made to invent FlashAttention or online softmax.

Triton tutorial source is distributed under the MIT license, copyright OpenAI. Where the implementation adapts that structure, retain this notice:

Copyright (c) OpenAI. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to inclusion of this copyright and permission notice. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

- [FlashAttention paper](https://arxiv.org/abs/2205.14135): IO-aware exact attention.
- [PagedAttention paper](https://arxiv.org/abs/2309.06180): production KV memory management; this repo's materializing gather is a simplified teaching implementation.
- [PyTorch 2.6 SDPA reference](https://pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html): causal alignment, GQA and backend selection.
- [RMSNorm paper](https://arxiv.org/abs/1910.07467): root mean square layer normalization.

Dependencies retain their own licenses. No pretrained model weights or third-party datasets are required.
