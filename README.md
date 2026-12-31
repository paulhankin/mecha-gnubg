# mecha-gnubg: an unofficial fork of GNU Backgammon

This is a fork of [GNU Backgammon](https://www.gnu.org/software/gnubg/) (gnubg)
with a faster evaluation and retrained neural nets. It is not the official
repository, and the GNU Backgammon project has not reviewed or endorsed it. For
releases, support and bug reports of gnubg itself, go to
[its own site](https://www.gnu.org/software/gnubg/) and
[its own repository](https://git.savannah.gnu.org/cgit/gnubg.git).
Please don't report problems with this fork there.

## The changes are written by an LLM

**All the code changes in this fork, their tests and their commit messages were
written by a large language model (Claude, made by Anthropic), at the request
and under the direction of Paul Hankin. The retrained nets were also made with
training code written by it.** The results below are its own measurements.
Nobody else has reviewed this work yet: judge it accordingly.

Everything else is the work of the GNU Backgammon authors, see [`AUTHORS`](non-src/AUTHORS).

## What is different from gnubg

Compared with gnubg's development version of 17 December 2026 (1.08.003):

| Branch | Contents |
|---|---|
| `master` | gnubg unchanged, with this note |
| `fix-cubeful-cache-key` | A bug fix: 2-ply and deeper cubeful equities could depend on what had been evaluated before, as the cache mixed values that used different cube efficiencies |
| `faster-eval` | Faster evaluations with the same results as gnubg, and the fix above |
| `faster-eval-inexact` | More speed, for equities that differ by about 0.000003 on average |
| `avx512` | The same with AVX-512 instructions, `--enable-simd=avx512`; `build-znver4.sh` makes the fastest build for AMD Zen 4 processors |
| `retrained-weights` | gnubg's code with retrained nets (`gnubg.weights`) |
| `mecha` | `avx512` with newer, stronger nets than those of `retrained-weights`. This is what `mecha-gnubg-4P` plays with on [backgammonengines.com](https://backgammonengines.com), since 31 December 2026 |

**Speed.** Microseconds to evaluate one position, one thread of an AMD EPYC
9554P. Plies are counted gnubg's way, from 0:

| | gnubg | `faster-eval-inexact` | `avx512` |
|---|---|---|---|
| 0-ply | 2.5 | 1.3 | 0.74 |
| 1-ply | 379 | 154 | 79 |
| 2-ply | 5,912 | 2,518 | 1,297 |
| 3-ply | 163,512 | 60,597 | 32,734 |

**Strength.** The nets of `retrained-weights` against gnubg's, both at the same depth,
cubeful money games, luck subtracted, with one standard error:

| | Points per game | Games |
|---|---|---|
| 0-ply | +0.023 ± 0.002 | 12,000 |
| 1-ply | +0.019 ± 0.002 | 8,000 |
| 2-ply | +0.012 ± 0.003 | 4,000 |

The nets of `mecha` against those of `retrained-weights`, measured the same way:

| | Points per game | Games |
|---|---|---|
| 1-ply | +0.0058 ± 0.0009 | 40,000 |
| 2-ply | +0.0022 ± 0.0007 | 40,000 |

**Not tested:** the strength at 3-ply and in match play, and the graphical
interface.

## License

The same as GNU Backgammon: GNU General Public License, version 3 or later, see
`COPYING`. gnubg's own README is in [`README`](README).
