/*
    This file is part of darktable,
    copyright (c) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

// Mimizan X-Trans demultiplexer, see src/iop/demosaicing/mimizan_xtrans.c

#include "colorspace.h"

static inline float2 _cmul(const float2 a, const float2 b)
{
  return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// a * conj(b)
static inline float2 _cmulc(const float2 a, const float2 b)
{
  return (float2)(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

static inline float2 _conj(const float2 a)
{
  return (float2)(a.x, -a.y);
}

static inline float _sample(global const float *mc, const int width, const int fx, const int fy,
                            const int fw, const int fh, const int x, const int y)
{
  return mc[(fy + fold_mirror(y - fy, fh - 1)) * width + fx + fold_mirror(x - fx, fw - 1)];
}

// x0, y0 and the kept size of window w
static inline int4 _window(const int w, const int nwx, const int sx, const int sy, const int width,
                           const int height)
{
  const int x0 = (w % nwx) * sx, y0 = (w / nwx) * sy;
  return (int4)(x0, y0, min(sx, width - x0), min(sy, height - y0));
}

// the mosaic under the sRGB curve
kernel void
mimizan_curve(read_only image2d_t in, global float *mc, const int width, const int height)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  mc[y * width + x] = linear_to_srgb(readsingle(in, x, y));
}

// the window at (ox, oy), mirrored about the frame outside it
kernel void
mimizan_gather(global const float *mc, global float2 *spec, const int offset, const int width, const int fx,
               const int fy, const int fw, const int fh, const int ox, const int oy, const int tw, const int th)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= tw || y >= th) return;
  spec[offset + y * tw + x] = (float2)(_sample(mc, width, fx, fy, fw, fh, ox + x, oy + y), 0.0f);
}

/* nb blocks of h rows of w out of in, transposed into nb blocks of w rows of h,
   through 16 x 16 tiles */
kernel void
mimizan_transpose(global const float2 *in, const int in_offset, global float2 *out, const int out_offset,
                  const int w, const int h, const int nb, local float2 *tile)
{
  const int lx = get_local_id(0), ly = get_local_id(1);
  const int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16;
  const int x = gx0 + lx, y = gy0 + ly;
  if(x < w && y < nb * h) tile[ly * 17 + lx] = in[in_offset + y * w + x];
  barrier(CLK_LOCAL_MEM_FENCE);
  const int sy = gy0 + lx, sx = gx0 + ly;
  if(sx < w && sy < nb * h)
  {
    const int j = sy / h, row = sy - j * h;
    out[out_offset + j * w * h + sx * h + row] = tile[lx * 17 + ly];
  }
}

/* Stockham transform of one line of n per work group: n3 stages of radix 3,
   n4 of radix 4, n2 of radix 2. sign > 0 gives the inverse, unscaled. The
   lines belong to windows of wsize elements, per lines each. */
kernel void
mimizan_fft(global float2 *buf, const int offset, global const float2 *root, const int n, const int lines,
            const int per, const int wsize, const int pair, const int npair, const int n3, const int n4,
            const int n2, const float sign, local float2 *la, local float2 *lb)
{
  const int line = get_group_id(0);
  const int lid = get_local_id(0);
  const int ls = get_local_size(0);
  if(line >= lines) return;
  global float2 *base = buf + offset + (line / per) * wsize + (line % per) * n;
  // the first npair windows take i times the window pair elements on as their imaginary part
  const int paired = line / per < npair;
  for(int i = lid; i < n; i += ls)
  {
    const float2 q = paired ? base[i + pair] : (float2)(0.0f, 0.0f);
    la[i] = base[i] + (float2)(-q.y, q.x);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const int inverse = sign > 0.0f;
  const float2 w3 = (float2)(-0.5f, inverse ? 0.86602540378443865f : -0.86602540378443865f);
  const float2 w9 = _cmul(w3, w3);
  local float2 *a = la;
  local float2 *b = lb;
  int len = n, s = 1;
  for(int r = 0; r < n3 + n4 + n2; r++)
  {
    const int p = r < n3 ? 3 : r < n3 + n4 ? 4 : 2;
    const int m = len / p;
    const int step = n / len;
    for(int idx = lid; idx < m * s; idx += ls)
    {
      const int j = idx / s;
      const int q = idx - j * s;
      // j * step * k < n for every k < p
      float2 t1 = root[j * step];
      if(inverse) t1 = _conj(t1);
      if(p == 2)
      {
        const float2 a0 = a[q + s * j], a1 = a[q + s * (j + m)];
        b[q + s * (2 * j)] = a0 + a1;
        b[q + s * (2 * j + 1)] = _cmul(a0 - a1, t1);
      }
      else if(p == 4)
      {
        float2 t2 = root[2 * j * step], t3 = root[3 * j * step];
        if(inverse)
        {
          t2 = _conj(t2);
          t3 = _conj(t3);
        }
        const float2 a0 = a[q + s * j], a1 = a[q + s * (j + m)];
        const float2 a2 = a[q + s * (j + 2 * m)], a3 = a[q + s * (j + 3 * m)];
        const float2 e0 = a0 + a2, e1 = a0 - a2, o0 = a1 + a3, o1 = a1 - a3;
        // o1 times -i, or i for the inverse
        const float2 r1 = inverse ? (float2)(-o1.y, o1.x) : (float2)(o1.y, -o1.x);
        b[q + s * (4 * j)] = e0 + o0;
        b[q + s * (4 * j + 1)] = _cmul(e1 + r1, t1);
        b[q + s * (4 * j + 2)] = _cmul(e0 - o0, t2);
        b[q + s * (4 * j + 3)] = _cmul(e1 - r1, t3);
      }
      else
      {
        float2 t2 = root[2 * j * step];
        if(inverse) t2 = _conj(t2);
        const float2 a0 = a[q + s * j], a1 = a[q + s * (j + m)], a2 = a[q + s * (j + 2 * m)];
        b[q + s * (3 * j)] = a0 + a1 + a2;
        b[q + s * (3 * j + 1)] = _cmul(a0 + _cmul(w3, a1) + _cmul(w9, a2), t1);
        b[q + s * (3 * j + 2)] = _cmul(a0 + _cmul(w9, a1) + _cmul(w3, a2), t2);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    local float2 *t = a;
    a = b;
    b = t;
    len = m;
    s *= p;
  }
  for(int i = lid; i < n; i += ls) base[i] = a[i];
}

static inline float _bin_freq(const int i, const int n)
{
  const float f = fp32_div((float)i, (float)n);
  return 2 * i <= n ? f : f - 1.0f;
}

static inline float2 _power(const float fu, const float fv, const float alpha, const float alpha_c,
                            const float f0, const float lens, const int oriented, const float theta,
                            const float kexp)
{
  const float r2 = fu * fu + fv * fv;
  const float base = fp32_div(f0 * f0 + r2, f0 * f0 + 0.0625f);
  const float lp = dtcl_exp(-4.0f * M_PI_F * M_PI_F * lens * lens * r2);
  float dir = 1.0f;
  if(oriented && r2 > 0.0f)
  {
    const float c = fp32_div(fu * cos(theta) + fv * sin(theta), sqrt_refined(r2));
    const float d = fmax(dtcl_pow(c * c, kexp), 1e-3f);
    const float detail = fp32_div(r2, r2 + 0.03f * 0.03f);
    dir = detail * d + (1.0f - detail);
  }
  return (float2)(lp * dir * dtcl_pow(base, -0.5f * alpha), lp * dir * dtcl_pow(base, -0.5f * alpha_c));
}

// the luminance and the two chrominance powers of one bin of one set under the prior
kernel void
mimizan_powers(global float *powers, global float *lum, const int tw, const int th, const float alpha,
               const float alpha_c, const float f0, const float chroma0, const float chroma1, const float lens,
               const int oriented, const float theta, const float kexp)
{
  const int set = get_global_id(0);
  const int n = get_global_id(1);
  const int qw = tw / 6, qh = th / 6;
  const int sets = qw * (qh / 2 + 1);
  if(set >= sets || n >= 36) return;
  const int u0 = set / (qh / 2 + 1), v0 = set - u0 * (qh / 2 + 1);
  const int u = u0 + (n % 6) * qw, v = v0 + (n / 6) * qh;
  const float fu = _bin_freq(u, tw), fv = _bin_freq(v, th);
  float2 p = _power(fu, fv, alpha, alpha_c, f0, lens, oriented, theta, kexp);
  // a bin at half the sampling rate stands for +1/2 and -1/2
  if(oriented && (2 * u == tw || 2 * v == th))
  {
    const float2 r = 2 * u == tw ? _power(-fu, fv, alpha, alpha_c, f0, lens, oriented, theta, kexp)
                                 : _power(fu, -fv, alpha, alpha_c, f0, lens, oriented, theta, kexp);
    p = 0.5f * (p + r);
  }
  lum[n * sets + set] = p.x;
  powers[n * sets + set] = p.y * chroma0;
  powers[(36 + n) * sets + set] = p.y * chroma1;
}

/* Covariance of the bins of one block of one set under the prior, its
   Cholesky factor and log det, by one work item. The carriers couple the 36
   bins of a set only within blocks of MX_BLOCK bins. An entry of G is the sum
   of its nterms[] terms, coef times one of the powers the block needs: need[]
   holds per block the chrominance powers (0..71) and luminances (72 + bin)
   its terms take. Sets are numbered with v0 fastest, as transposed spectra are
   stored; factors and powers are stored entry by entry across the sets, so
   that neighbouring sets read together. */
#define MX_BLOCK 9
#define MX_BLOCK_PACKED (MX_BLOCK * (MX_BLOCK + 1) / 2)
#define MX_TERMS 24
#define MX_NEED 27
kernel void
mimizan_factor(global float2 *factors, global float *logdets, global const float *powers,
               global const float *lum, constant int *members, constant int *need, constant int *nneed,
               constant int *nterms, constant int *src, constant float2 *coef, const int tw, const int th,
               const float noise, local float *pw)
{
  const int set = get_global_id(0);
  const int blk = get_global_id(1);
  const int qw = tw / 6, qh = th / 6;
  const int sets = qw * (qh / 2 + 1);
  if(set >= sets) return;
  const int v0 = set % (qh / 2 + 1);
  constant int *m = members + blk * MX_BLOCK;

  // the powers the terms take, in local memory as the terms index them
  local float *sp = pw + get_local_id(0) * MX_NEED;
  for(int q = 0; q < nneed[blk]; q++)
  {
    const int k = need[blk * MX_NEED + q];
    sp[q] = k < 72 ? powers[k * sets + set] : lum[(k - 72) * sets + set];
  }

  // G, lower triangle packed by rows
  float2 g[MX_BLOCK_PACKED];
  #pragma unroll
  for(int e = 0; e < MX_BLOCK_PACKED; e++)
  {
    const int t0 = (blk * MX_BLOCK_PACKED + e) * MX_TERMS;
    float2 v = (float2)(0.0f, 0.0f);
    for(int t = 0; t < nterms[blk * MX_BLOCK_PACKED + e]; t++) v += coef[t0 + t] * sp[src[t0 + t]];
    g[e] = v;
  }
  #pragma unroll
  for(int q = 0; q < MX_BLOCK; q++) g[q * (q + 1) / 2 + q].x += noise;

  // G = L L^H
  float s = 0.0f;
  #pragma unroll
  for(int j = 0; j < MX_BLOCK; j++)
  {
    const float d = sqrt_refined(fmax(g[j * (j + 1) / 2 + j].x, FLT_MIN));
    const float id = dtcl_recip(d);
    s += 2.0f * dtcl_log(d);
    g[j * (j + 1) / 2 + j] = (float2)(d, 0.0f);
    #pragma unroll
    for(int i = j + 1; i < MX_BLOCK; i++) g[i * (i + 1) / 2 + j] *= id;
    #pragma unroll
    for(int i = j + 1; i < MX_BLOCK; i++)
      #pragma unroll
      for(int k = j + 1; k <= i; k++) g[i * (i + 1) / 2 + k] -= _cmulc(g[i * (i + 1) / 2 + j], g[k * (k + 1) / 2 + j]);
  }

  // into the packed 36 x 36 factor; the members of a block ascend
  #pragma unroll
  for(int q = 0; q < MX_BLOCK; q++)
    #pragma unroll
    for(int r = 0; r <= q; r++) factors[(m[q] * (m[q] + 1) / 2 + m[r]) * sets + set] = g[q * (q + 1) / 2 + r];
  const int mirrored = v0 != 0 && 2 * v0 != qh;
  logdets[blk * sets + set] = mirrored ? 2.0f * s : s;
}

// the log det per pixel of the window: the sum over the sets times scale, by one work group
kernel void
mimizan_logdet(global const float *logdets, global float *logdet, const int sets, const float scale,
               local float *part)
{
  const int lid = get_local_id(0);
  const int ls = get_local_size(0);
  float s = 0.0f;
  for(int k = lid; k < sets; k += ls) s += logdets[k];
  part[lid] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for(int step = ls / 2; step > 0; step /= 2)
  {
    if(lid < step) part[lid] += part[lid + step];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(lid == 0) logdet[0] = part[0] * scale;
}

/* The estimate on one window: C1 + i*C2 into z1 and G^-1 M into z2, at the
   bins of each held set and of its mirror. One work item per held set.
   Spectra are transposed: bin (u, v) is at u * th + v.
   from holds, per chrominance and bin, the bins its carriers bring it from. */
kernel void
mimizan_solve(global const float2 *specs, const int offset, global float2 *z1s, global float2 *z2s,
              global const float2 *factors, global const float *powers,
              constant float2 *rec, constant int *members, const int tw, const int th, const int nb)
{
  const int set = get_global_id(0);
  const int w = get_global_id(1);
  const int qw = tw / 6, qh = th / 6;
  const int sets = qw * (qh / 2 + 1);
  if(set >= sets || w >= nb) return;
  const int u0 = set / (qh / 2 + 1), v0 = set - u0 * (qh / 2 + 1);
  global const float2 *l = factors + set;
  global const float2 *spec = specs + offset + w * tw * th;
  global float2 *z1 = z1s + w * tw * th;
  global float2 *z2 = z2s + w * tw * th;
  // the bins in the order of the blocks of G, the members of a block ascending; the loops
  // are unrolled, so that y is indexed by constants and stays in registers
  float2 y[36];
  #pragma unroll
  for(int p = 0; p < 36; p++)
  {
    const int i = members[p];
    y[p] = spec[(u0 + (i % 6) * qw) * th + v0 + (i / 6) * qh];
  }

  #pragma unroll
  for(int b = 0; b < 36; b += MX_BLOCK)
  {
    // L z = y
    #pragma unroll
    for(int p = b; p < b + MX_BLOCK; p++)
    {
      const int i = members[p];
      float2 v = y[p];
      #pragma unroll
      for(int q = b; q < p; q++) v -= _cmul(l[(i * (i + 1) / 2 + members[q]) * sets], y[q]);
      y[p] = v * dtcl_recip(l[(i * (i + 1) / 2 + i) * sets].x);
    }
    // L^H x = z
    #pragma unroll
    for(int p = b + MX_BLOCK - 1; p >= b; p--)
    {
      const int i = members[p];
      const float2 x = y[p] * dtcl_recip(l[(i * (i + 1) / 2 + i) * sets].x);
      y[p] = x;
      #pragma unroll
      for(int q = b; q < p; q++) y[q] -= _cmul(_conj(l[(i * (i + 1) / 2 + members[q]) * sets]), x);
    }
  }

  // G^-1 M at the bins of the set and of its mirror
  const int mirrored = v0 != 0 && 2 * v0 != qh;
  #pragma unroll
  for(int p = 0; p < 36; p++)
  {
    const int i = members[p];
    const int x = u0 + (i % 6) * qw, v = v0 + (i / 6) * qh;
    z2[x * th + v] = y[p];
    if(mirrored) z2[((tw - x) % tw) * th + th - v] = _conj(y[p]);
  }

  // C1 + i*C2 of every bin: the first chrominance from the bins of its block, the second
  // from those of the partner block b ^ 1
  #pragma unroll
  for(int b = 0; b < 36 / MX_BLOCK; b++)
    #pragma unroll
    for(int p = 0; p < MX_BLOCK; p++)
    {
      const int e = b * MX_BLOCK + p;
      float2 c0 = (float2)(0.0f, 0.0f), c1 = (float2)(0.0f, 0.0f);
      #pragma unroll
      for(int q = 0; q < MX_BLOCK; q++)
      {
        c0 += _cmul(rec[e * MX_BLOCK + q], y[b * MX_BLOCK + q]);
        c1 += _cmul(rec[(36 + e) * MX_BLOCK + q], y[(b ^ 1) * MX_BLOCK + q]);
      }
      const int i = members[e];
      c0 *= powers[i * sets + set];
      c1 *= powers[(36 + i) * sets + set];
      const int x = u0 + (i % 6) * qw, v = v0 + (i / 6) * qh;
      z1[x * th + v] = (float2)(c0.x - c1.y, c0.y + c1.x);
      if(mirrored) z1[((tw - x) % tw) * th + th - v] = (float2)(c0.x + c1.y, c1.x - c0.y);
    }
}

/* The horizontal pass of the evidence window over the kept columns of the
   windows w0 .. w0 + nb - 1, on the kept rows and r rows around them, which
   the margin holds. A work group takes get_local_size(0) columns of a row: e
   holds m * G^-1 m of them and of r columns on either side. Window j is in the
   real part of window j of z2, or in the imaginary part of window j - pairs. */
kernel void
mimizan_score_h(global const float2 *z2, global const float *mc, global float *out, const int width,
                const int height, const int fx, const int fy, const int fw, const int fh, const int tw,
                const int th, const int w0, const int nb, const int nwx, const int sx, const int sy,
                const int margin, constant float *kern, const int r, const float scale, const int pairs,
                local float *e)
{
  const int lid = get_local_id(0);
  const int ls = get_local_size(0);
  const int j = get_global_id(1) / (sy + 2 * r);
  const int valid = j < nb;
  const int4 win = _window(w0 + (valid ? j : 0), nwx, sx, sy, width, height);
  const int y = get_global_id(1) - j * (sy + 2 * r) + margin - r;
  const int x0 = get_group_id(0) * ls + margin;
  global const float2 *z = z2 + (j < pairs ? j : j - pairs) * tw * th + y * tw;
  for(int t = lid; t < ls + 2 * r; t += ls)
  {
    const int x = x0 - r + t;
    float v = 0.0f;
    if(valid && y < margin + win.w + r && x < margin + win.z + r)
      v = (j < pairs ? z[x].x : z[x].y) * scale
          * _sample(mc, width, fx, fy, fw, fh, win.x - margin + x, win.y - margin + y);
    e[t] = v;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int x = x0 + lid;
  if(!valid || x >= margin + win.z || y >= margin + win.w + r) return;
  float s = 0.0f;
  for(int t = -r; t <= r; t++) s += kern[t + r] * e[lid + r + t];
  out[j * tw * th + y * tw + x] = s;
}

// separable Gaussian, reflect-101 borders
kernel void
mimizan_blur_h(global const float *in, global float *out, const int w, const int h,
               constant float *kern, const int r)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  float s = 0.0f;
  for(int t = -r; t <= r; t++) s += kern[t + r] * in[y * w + fold_mirror(x + t, w - 1)];
  out[y * w + x] = s;
}

kernel void
mimizan_blur_v(global const float *in, global float *out, const int w, const int h,
               constant float *kern, const int r)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  float s = 0.0f;
  for(int t = -r; t <= r; t++) s += kern[t + r] * in[fold_mirror(y + t, h - 1) * w + x];
  out[y * w + x] = s;
}

// the running sums of C1, C2 and the weights, and the best score so far
kernel void
mimizan_init(global float4 *acc, const int n)
{
  const int k = get_global_id(0);
  if(k >= n) return;
  acc[k] = (float4)(0.0f, 0.0f, 0.0f, INFINITY);
}

/* the vertical pass of the evidence window, then the running sums of
   exp(-sharp/2 * (score - best)) against the best score so far, over the kept
   part of a window */
kernel void
mimizan_accumulate(global const float *score_h, global const float2 *z1, global float4 *acc, const int width,
                   const int height, const int tw, const int th, const int w0, const int nb, const int nwx,
                   const int sx, const int sy, const int margin, constant float *kern, const int r,
                   global const float *logdet, const float scale, const float sharp)
{
  const int b = get_global_id(1) / sy;
  if(b >= nb) return;
  const int4 win = _window(w0 + b, nwx, sx, sy, width, height);
  const int x = get_global_id(0);
  const int y = get_global_id(1) - b * sy;
  if(x >= win.z || y >= win.w) return;
  const int j = b * tw * th + (y + margin) * tw + x + margin;
  float score = 0.0f;
  for(int t = -r; t <= r; t++) score += kern[t + r] * score_h[j + t * tw];
  const float s = dtcl_log(fmax(score, FLT_MIN)) + logdet[0];
  const int i = (win.y + y) * width + win.x + x;
  float4 a = acc[i];
  if(s < a.w)
  {
    const float down = isfinite(a.w) ? dtcl_exp(-0.5f * sharp * (a.w - s)) : 0.0f;
    a = (float4)(a.x * down, a.y * down, a.z * down, s);
  }
  const float behind = 0.5f * sharp * (s - a.w);
  if(behind <= 42.0f)
  {
    const float wt = dtcl_exp(-behind);
    const float2 c = z1[j] * scale;
    a += (float4)(wt * c.x, wt * c.y, wt, 0.0f);
  }
  acc[i] = a;
}

kernel void
mimizan_chroma(global const float4 *acc, global float *c1, global float *c2, const int n)
{
  const int k = get_global_id(0);
  if(k >= n) return;
  const float4 a = acc[k];
  c1[k] = fp32_div(a.x, a.z);
  c2[k] = fp32_div(a.y, a.z);
}

static inline float _lum(global const float *mc, global const float *c1, global const float *c2,
                         constant float *pat, const int k, const int x, const int y)
{
  const int t = (y % 6) * 6 + x % 6;
  return mc[k] - c1[k] * pat[t] - c2[k] * pat[36 + t];
}

static inline float3 _rgb(const float lum, const float c1, const float c2, const float g)
{
  return (float3)(lum - g * c1 + c2, lum + (1.0f - g) * c1, lum - g * c1 - c2);
}

// one channel of the separation under the curve
kernel void
mimizan_channel(global const float *mc, global const float *c1, global const float *c2, global float *out,
                const int w, const int h, constant float *pat, const float g, const int channel)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const int k = y * w + x;
  const float3 rgb = _rgb(_lum(mc, c1, c2, pat, k, x, y), c1[k], c2[k], g);
  out[k] = channel == 0 ? rgb.x : channel == 1 ? rgb.y : rgb.z;
}

kernel void
mimizan_product(global const float *a, global const float *b, global float *out, const int n)
{
  const int k = get_global_id(0);
  if(k >= n) return;
  out[k] = a[k] * b[k];
}

// the line through the window's colours: the means of r, g, b and their second moments
kernel void
mimizan_refine(global const float *mc, global const float *c1, global const float *c2,
               global const float *mr, global const float *mg, global const float *mb,
               global const float *srr, global const float *sgg, global const float *sbb,
               global const float *srg, global const float *srb, global const float *sgb,
               global float *n1, global float *n2, const int w, const int h,
               constant float *pat, const float g, global const unsigned char (*const xtrans)[6],
               const float hold, const float floor, const float power)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const int k = y * w + x;
  const float old1 = c1[k], old2 = c2[k];
  n1[k] = old1;
  n2[k] = old2;
  const float mu[3] = { mr[k], mg[k], mb[k] };
  const float m00 = srr[k] - mu[0] * mu[0];
  const float m11 = sgg[k] - mu[1] * mu[1];
  const float m22 = sbb[k] - mu[2] * mu[2];
  const float m01 = srg[k] - mu[0] * mu[1];
  const float m02 = srb[k] - mu[0] * mu[2];
  const float m12 = sgb[k] - mu[1] * mu[2];
  const float s[3][3] = { { m00, m01, m02 }, { m01, m11, m12 }, { m02, m12, m22 } };
  const float trace = m00 + m11 + m22;
  if(trace <= FLT_MIN) return;
  int start = 0;
  for(int a = 1; a < 3; a++)
    if(s[a][a] > s[start][start]) start = a;
  float d[3] = { s[start][0], s[start][1], s[start][2] };
  float lambda = 0.0f;
  for(int it = 0; it < 12; it++)
  {
    const float norm = fmax(sqrt_refined(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), FLT_MIN);
    for(int c = 0; c < 3; c++) d[c] = fp32_div(d[c], norm);
    float next[3];
    for(int c = 0; c < 3; c++) next[c] = s[c][0] * d[0] + s[c][1] * d[1] + s[c][2] * d[2];
    lambda = next[0] * d[0] + next[1] * d[1] + next[2] * d[2];
    for(int c = 0; c < 3; c++) d[c] = next[c];
  }
  const float norm = fmax(sqrt_refined(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), FLT_MIN);
  for(int c = 0; c < 3; c++) d[c] = fp32_div(d[c], norm);
  const float on_line = clipf(0.5f * (fp32_div(3.0f * lambda, trace) - 1.0f));
  const float dc0 = d[1] - 0.5f * (d[0] + d[2]), dc1 = 0.5f * (d[0] - d[2]);
  const float line_colour = lambda * (dc0 * dc0 + dc1 * dc1);
  const float colour = m11 + 0.25f * (m00 + m22 + 2.0f * m02) - (m01 + m12) + 0.25f * (m00 + m22 - 2.0f * m02);
  const float colour_on_line = clipf(fp32_div(line_colour, fmax(colour, FLT_MIN)));
  const float trust = dtcl_pow(on_line * colour_on_line, power) * fp32_div(line_colour, line_colour + floor * floor);
  const float3 first = _rgb(_lum(mc, c1, c2, pat, k, x, y), old1, old2, g);
  const float fv[3] = { first.x, first.y, first.z };
  float t_first = 0.0f;
  for(int c = 0; c < 3; c++) t_first += d[c] * (fv[c] - mu[c]);
  const int c = xtrans[y % 6][x % 6];
  const float t = fp32_div(hold * t_first + d[c] * (mc[k] - mu[c]), hold + d[c] * d[c] + 1e-9f);
  const float xn0 = mu[0] + d[0] * t, xn1 = mu[1] + d[1] * t, xn2 = mu[2] + d[2] * t;
  n1[k] = old1 + trust * (xn1 - 0.5f * (xn0 + xn2) - old1);
  n2[k] = old2 + trust * (0.5f * (xn0 - xn2) - old2);
}

// what the luminance has between neighbours, squared
kernel void
mimizan_rough(global const float *mc, global const float *c1, global const float *c2, global float *out,
              const int w, const int h, constant float *pat)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const int xm = fold_mirror(x - 1, w - 1), xp = fold_mirror(x + 1, w - 1);
  const int ym = fold_mirror(y - 1, h - 1), yp = fold_mirror(y + 1, h - 1);
  const float v = _lum(mc, c1, c2, pat, y * w + x, x, y)
                  - 0.25f * (_lum(mc, c1, c2, pat, y * w + xm, xm, y) + _lum(mc, c1, c2, pat, y * w + xp, xp, y)
                     + _lum(mc, c1, c2, pat, ym * w + x, x, ym) + _lum(mc, c1, c2, pat, yp * w + x, x, yp));
  out[y * w + x] = v * v;
}

// kept where the luminance comes out smoother than before
kernel void
mimizan_blend(global const float *before, global const float *after, global const float *n1,
              global const float *n2, global float *c1, global float *c2, const int n, const float check)
{
  const int k = get_global_id(0);
  if(k >= n) return;
  const float keep = dtcl_recip(1.0f + dtcl_pow(fp32_div(after[k], fmax(before[k], FLT_MIN)), check));
  c1[k] += keep * (n1[k] - c1[k]);
  c2[k] += keep * (n2[k] - c2[k]);
}

kernel void
mimizan_output(global const float *mc, global const float *c1, global const float *c2,
               write_only image2d_t out, const int w, const int h, constant float *pat, const float g)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const int k = y * w + x;
  const float3 rgb = _rgb(_lum(mc, c1, c2, pat, k, x, y), c1[k], c2[k], g);
  write_imagef(out, (int2)(x, y),
               (float4)(fmax(0.0f, srgb_to_linear(rgb.x)), fmax(0.0f, srgb_to_linear(rgb.y)),
                        fmax(0.0f, srgb_to_linear(rgb.z)), 0.0f));
}
