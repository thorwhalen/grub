# About this build

This documentation was built on **2026-12-23 21:43 UTC** from commit fc9047d on branch master, for **grub 0.1.12** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.12) is behind the latest release on PyPI (0.1.13): `pip install grub` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | fc9047d807a68c8ad4e7bc4b3c5fe9e41b7979b0 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/grub       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/grub                                                               |
| Run          | 51444649164                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | fc9047d807a68c8ad4e7bc4b3c5fe9e41b7979b0 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #3e50a0                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.13, newer than the documented version (0.1.12).

## Reproduce

```bash
git clone https://github.com/thorwhalen/grub && cd grub
git checkout fc9047d807a68c8ad4e7bc4b3c5fe9e41b7979b0
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
