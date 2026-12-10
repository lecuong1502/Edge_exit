# Third-party code

Every dependency of the C++/CUDA tier is listed here with its pinned version and license.
Adding a dependency needs the author's approval (see `AGENTS.md`).

| Name | Version | License | How it is obtained | Used for |
|---|---|---|---|---|
| GoogleTest | v1.15.2 | BSD-3-Clause ([`googletest/LICENSE`](googletest/LICENSE)) | CMake `FetchContent`, pinned by archive SHA-256 in the top-level `CMakeLists.txt` | C++ unit tests only; not linked into NanoInfer |

Python dependencies are pinned in `uv.lock`.
