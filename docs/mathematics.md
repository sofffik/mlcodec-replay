# Mathematics

Why a restored step has exactly the bits of the original one, what a stored step costs, and when recomputation is cheaper. The page
follows the source: [`replay.c`](../src_c/replay.c), [`stream.c`](../src_c/stream.c), [`codec.h`](../mlcodec_replay/_gpu/codec.h) and
[`_stream.py`](../mlcodec_replay/_stream.py).

Every statement has one of these labels:

| Label | Meaning |
| --- | --- |
| **Proved** | Follows from the definitions on this page |
| **Tested** | Compared bit for bit by the tests or in a recorded run |
| **Measured** | A number from [Results](results.md), true for that model and card |

## 1. The step of an optimizer

A state $s_t$ holds for every parameter the weight $w$ and, with AdamW, two moments $m$ and $v$: three FP32 numbers, 12 bytes. With the gradient $g$ and the
settings of the step, AdamW computes

$$m' = \beta_1 m + (1-\beta_1)\,g, \qquad v' = \beta_2 v + (1-\beta_2)\,g^2,$$

$$w' = (1-\eta\lambda)\,w \;-\; \frac{\eta}{1-\beta_1^t}\cdot\frac{m'}{\sqrt{v'}/\sqrt{1-\beta_2^t}+\varepsilon}.$$

So the next state is a function of the present one and of $g$: $s_{t+1} = F(s_t, g_t)$. The gradient has 4 bytes per parameter instead of 12, or 2 if its values are
BF16. SGD has the same form with one momentum buffer.

## 2. From formulas to bits

In floating point the formula does not determine the result: the order of the operations, fused multiply-adds and the precision of the constants change the last bits.
Let $F$ be what PyTorch really computed and $\hat F$ the recipe of Replay, one fixed order of IEEE-754 operations. The recipes use only addition, multiplication, division,
square root and fused multiply-add. IEEE-754 defines the result of each of them uniquely. Everything that needs `pow()`, such as $\beta_1^t$, is computed once by the writer and
stored. Every NaN in the result is replaced by one fixed NaN.

**$\hat F$ gives the same bits on every processor that follows IEEE-754.** *Proved* for the operations above, if the compiler neither contracts nor reorders them, which the
build switches off. *Tested* on x86-64, and between the C library and the CUDA kernels.

The writer stores the coded gradient and a correction

$$c_t = s_{t+1} \ominus \hat F(s_t, g_t),$$

where $\ominus$ is a difference of words that can be undone without loss. If all bits agree, $c_t$ is empty and only a checksum is stored.

**Every restored state is exact.** *Proved* by induction: the full state $s_0$ is stored as it is. If $s_t$ is right, the reader computes $\hat F(s_t, g_t)$ with the same bits as
the writer and undoes the difference: $\hat F(s_t, g_t) \oplus c_t = s_{t+1}$. Nothing was assumed about how close $\hat F$ is to $F$. A bad recipe makes $c_t$ large and never makes
the result wrong.

`gpu_writer()` does not compute $c_t$. It compares checksums of $s_{t+1}$ and $\hat F(s_t, g_t)$. If they differ, it stores a full state. There the statement holds up to the
probability in the next section.

## 3. The checksum

For an array of 32-bit words $x_0, x_1, \dots$

$$H(x) = \sum_i x_i\,k_i \bmod 2^{64}, \qquad k_i = \mathrm{mix}(i) \mathbin{|} 1,$$

where $\mathrm{mix}$ scrambles the position, so $k_i$ is an odd number below $2^{32}$. A sum can be computed in any order, in parts, on many GPU threads.

- **A change of a single word is always found.** *Proved:* $H$ changes by $d\,k_i$ with $0 < |d| < 2^{32}$ and $0 < k_i < 2^{32}$, so $0 < |d\,k_i| < 2^{64}$, which is not 0 modulo $2^{64}$.
- **Random damage of several words is missed with probability at most $2^{-32}$.** *Proved* if one of the damaged words is replaced by a uniformly random one: fix all other changes. Because $k_i$ is
  odd, $d\,k_i \equiv r \pmod{2^{64}}$ has one solution $d$, so at most one of the $2^{32}$ words fits.
- **One exchange is never found.** *Proved:* $\mathrm{mix}$ is one-to-one on 32-bit numbers, and "$|\,1$" merges its values in pairs. So every place below $2^{32}$ has exactly one partner with the same $k$.
  If exactly these two words change places, $H$ stays the same. The weights $2\,\mathrm{mix}(i)+1$ would not have this weakness; the format cannot change them any more.
- **It is no protection from forgery.** Anyone can compute a change that keeps $H$.

## 4. The gradient stream

This is the form of `level="adaptive"`. Each value is written as sign, exponent $e$ and mantissa.

**Exponents.** Neighbours in a gradient have a similar size, but rows and columns differ. For each part of 256 values the rounded mean $\bar e$ of the exponents of its nonzero values is stored in one
byte, and a Huffman code of at most 11 bits is used for $e - \bar e$. Parts of zeros cost nothing more.

**Mantissas.** They look random, so they are written as they are, without their trailing zeros. Let $t$ be the number of trailing zero bits. A nonzero FP32 value then costs

$$\ell_e + 1 + \ell_z + (22 - t) \ \text{bits},$$

with the lengths $\ell_e$ and $\ell_z \le 8$ of the codes for the exponent and for $t$; if the mantissa is 0, the last term is 0. Sums of a few BF16 values have many trailing zeros. This is why four added
batches cost 1.43 bytes and a dense FP32 gradient 2.44 (*measured*). If all values are BF16, $t$ is not stored and a nonzero value costs $\ell_e + 1 + 7$ bits.

This gives a check on the measured 0.92 bytes for BF16: these are 7.4 bits, less than the 9 that a nonzero value costs at least. So many values must be zero or predicted by the next step.

**Common vectors.** Rows of a gradient matrix are often almost multiples of a few vectors. The clearest case is the output table of a language model: the rows of all words that did not occur
are nearly proportional. For a matrix of $R \times C$ values the writer may store $r \le 16$ vectors, all in BF16, and predict

$$p_{ij} = \sum_{q=1}^{r} U_{iq} V_{qj}.$$

The prediction is computed in a fixed order, so it has the same bits everywhere (section 2). Stored is the distance of the true value from $p_{ij}$, counted in steps between neighbouring floating-point
numbers. That is a whole number and loses nothing. If it does not fit into the format, the value is stored raw.

The vectors cost at most $16\,r\,(R+C)$ bits. If a share $\rho$ of the squared length of a row is explained, the rest is shorter by the factor $\sqrt{1-\rho}$ and its values need about
$-\tfrac12\log_2(1-\rho)$ bits less. The writer keeps $r$ vectors if, on rows that were not used to find them,

$$-\tfrac12\,\overline{\log_2(1-\rho)} \;>\; 1.1\cdot\frac{16\,r\,(R+C)}{R\,C},$$

and if coding a sample of rows really becomes shorter. The first condition is an estimate that saves time. The second one decides. Neither affects exactness.

**Clipping.** Gradient clipping multiplies all gradients by one number $a < 1$. This fills the low bits of BF16 values, and a general compressor sees noise. Replay looks for $a$ again. If $g_i$ is the FP32 number
nearest to $a h_i$ with $h_i$ in BF16, then up to a power of two

$$\frac{G_i - \tfrac12}{H_i} \;\le\; A \;\le\; \frac{G_i + \tfrac12}{H_i},$$

where $G_i$, $H_i$ and $A$ are the significands as whole numbers. $H_i$ has 8 bits. The program tries the 128 possible $H$ of one value, and each further value either rules a candidate out or narrows the interval. Up to 64 values are
sampled. This is only a guess. Then *every* value is checked: $a\,h_i$, rounded once, must give the bits of $g_i$. If one does not, the gradient is stored as FP32. *Measured:* with clipping 0.92 bytes, as without; zstd needs 2.05.

## 5. The cost of going back

Let $S$ be the size of a full state, $D$ the size of a step and $K$ the distance between full states. The disk space for each step is

$$B = D + \frac{S}{K},$$

and going back to a step, averaged over all of them, takes

$$T = T_S + \frac{K-1}{2}\,\tau,$$

with the time $T_S$ to load a full state and $\tau$ to repeat one step.

*Measured* for Pythia-160m on a T4: $S = 1950$ MB, $D = 0.92 \cdot 1.02 \cdot 162.3 = 152$ MB, $T_S \approx 3$ s, $\tau = 0.13$ s. With $K = 100$ this gives $B = 172$ MB and $T = 9.4$ s. The table in
[Results](results.md#7-full-cost-against-snapshots-with-recomputation) has 170 MB and 9.5 s.

**When recomputation is cheaper.** Snapshots without steps need $S/K'$ for each step. They need as much space as Replay at $K' = S/B = 1950/172 \approx 11$. With a rarer snapshot they need less, but going back
then trains again, 1.47 s for each step instead of 0.13 s. So if training repeats exactly, snapshots every 12 steps or less often are cheaper on the disk, and Replay is for training that does not repeat.

---

Previous: [Related work](related-work.md) · [All pages](README.md) · Next: [Architecture](architecture.md)
