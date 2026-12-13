# fastlibjpeg

The optional `jpeg` feature builds the unmodified `src/` and `include/` trees
from [wrong-nebula/fastlibjpeg at 995d9a5](https://github.com/wrong-nebula/fastlibjpeg/tree/995d9a530d6950618acfd0f9a809ce887e8a4147).
The upstream MIT license is in [LICENSE](LICENSE).

When updating, copy both trees and the license from the same revision.
Check the per-file compiler flags in the upstream Makefile against
`../../build.rs` and run the native JPEG preview tests.
