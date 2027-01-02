// This file is part of PIQP.
//
// Copyright (c) 2024 EPFL
// Copyright (c) 2005-2022 by Timothy A. Davis.
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#ifndef PIQP_SPARSE_LDLT_TPP
#define PIQP_SPARSE_LDLT_TPP

#include <algorithm>

#include "piqp/sparse/ldlt.hpp"
#include "piqp/utils/tracy.hpp"

namespace piqp
{

namespace sparse
{

template<typename T, typename I>
void LDLt<T, I>::factorize_symbolic_upper_triangular(const SparseMat<T, I>& A)
{
    // reimplementation of LDL_symbolic in
    // https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/LDL/Source/ldl.c
    // see LDL_License.txt for license
    // we assume A has only the upper triangular part stored which simplifies the code from the original

    PIQP_TRACY_ZoneScopedN("piqp::LDLt::factorize_symbolic_upper_triangular");

    static_assert(!SparseMat<T, I>::IsRowMajor, "A has to be column major!");
    eigen_assert(A.rows() == A.cols() && "A has to be quadratic!");

    const isize n = A.rows();
    const I* Ap = A.outerIndexPtr();
    const I* Ai = A.innerIndexPtr();

    etree.resize(n);
    L_cols.resize(n + 1);
    L_nnz.resize(n);

    D.resize(n);
    D_inv.resize(n);

    work.flag.resize(n);
    work.pattern.resize(n);
    work.y.resize(n);
    work.y_gather.resize(n);

    Vec<I> row_counts = Vec<I>::Zero(n);

    for (isize k = 0; k < n; k++)
    {
        /* L(k,:) pattern: all nodes reachable in etree from nz in A(0:k-1,k) */
        etree[k] = -1;                   /* parent of k is not yet known */
        work.flag[k] = I(k);             /* mark node k as visited */
        L_nnz[k] = 0;                    /* count of nonzeros in column k of L */
        isize p2 = Ap[k + 1];
        for (isize p = Ap[k]; p < p2; p++)
        {
            /* A (i,k) is nonzero (original or permuted A) */
            isize i = Ai[p];
            /* follow path from i to root of etree, stop at flagged node */
            for (; work.flag[i] != k; i = etree[i])
            {
                /* find parent of i if not yet determined */
                if (etree[i] == -1) etree[i] = I(k);
                L_nnz[i]++;              /* L (k,i) is nonzero */
                row_counts[k]++;         /* count of nonzeros in row k of L */
                work.flag[i] = I(k);     /* mark i as visited */
            }
        }
    }
    /* construct Lp index array from Lnz column counts */
    L_cols[0] = 0;
    for (isize k = 0; k < n; k++)
    {
        L_cols[k + 1] = L_cols[k] + L_nnz[k];
    }

    const isize nnz_L = L_cols[n];
    L_ind.resize(nnz_L);
    L_vals.resize(nnz_L);

    // Detect fundamental supernode runs: etree[i] == i+1 and col_len[i] == col_len[i+1] + 1
    // implies Struct(L(:, i)) == {i+1} U Struct(L(:, i+1)) in identical ascending row order.
    Vec<I> snode_run(n);
    if (n > 0)
    {
        snode_run[n - 1] = 1;
        for (isize i = n - 2; i >= 0; i--)
        {
            if (etree[i] == i + 1 && L_nnz[i] == L_nnz[i + 1] + 1)
            {
                snode_run[i] = snode_run[i + 1] + 1;
            }
            else
            {
                snode_run[i] = 1;
            }
        }
    }

    isize num_sn = 0;
    for (isize i = 0; i < n; i += snode_run[i])
    {
        num_sn++;
    }
    snode_starts.resize(num_sn + 1);
    isize sn_idx = 0;
    for (isize i = 0; i < n; i += snode_run[i])
    {
        snode_starts[sn_idx++] = I(i);
    }
    snode_starts[sn_idx] = I(n);

    // Precompute L_ind once (entries are appended in strictly increasing row order k).
    L_nnz.setZero();
    for (isize k = 0; k < n; k++)
    {
        work.flag[k] = I(k);
        isize p2 = Ap[k + 1];
        for (isize p = Ap[k]; p < p2; p++)
        {
            isize i = Ai[p];
            for (; work.flag[i] != k; i = etree[i])
            {
                L_ind[L_cols[i] + L_nnz[i]++] = I(k);
                work.flag[i] = I(k);
            }
        }
    }

    // Transpose L's sparsity pattern into CSR so each row k lists its columns in ascending
    // topological order, then compress maximal supernode runs per row.
    Vec<I> row_ptr(n + 1);
    row_ptr[0] = 0;
    for (isize k = 0; k < n; k++)
    {
        row_ptr[k + 1] = row_ptr[k] + row_counts[k];
    }
    Vec<I> row_ind(nnz_L);
    Vec<I> row_pos = row_ptr.head(n);
    for (isize i = 0; i < n; i++)
    {
        isize p1 = L_cols[i];
        isize p2 = L_cols[i + 1];
        for (isize p = p1; p < p2; p++)
        {
            isize k = L_ind[p];
            row_ind[row_pos[k]++] = I(i);
        }
    }

    row_seg_ptr.resize(n + 1);
    row_seg_ptr[0] = 0;
    isize total_segs = 0;
    for (isize k = 0; k < n; k++)
    {
        isize r = row_ptr[k];
        isize r_end = row_ptr[k + 1];
        while (r < r_end)
        {
            isize i = row_ind[r];
            isize max_run = snode_run[i];
            isize b = 1;
            if (max_run > 1)
            {
                isize limit = (std::min)(max_run, r_end - r);
                while (b < limit && row_ind[r + b] == i + b)
                {
                    b++;
                }
            }
            total_segs++;
            r += b;
        }
        row_seg_ptr[k + 1] = I(total_segs);
    }

    row_seg_col.resize(total_segs);
    row_seg_len.resize(total_segs);
    isize seg_idx = 0;
    for (isize k = 0; k < n; k++)
    {
        isize r = row_ptr[k];
        isize r_end = row_ptr[k + 1];
        while (r < r_end)
        {
            isize i = row_ind[r];
            isize max_run = snode_run[i];
            isize b = 1;
            if (max_run > 1)
            {
                isize limit = (std::min)(max_run, r_end - r);
                while (b < limit && row_ind[r + b] == i + b)
                {
                    b++;
                }
            }
            row_seg_col[seg_idx] = I(i);
            row_seg_len[seg_idx] = I(b);
            seg_idx++;
            r += b;
        }
    }
}

template<typename T, typename I>
isize LDLt<T, I>::factorize_numeric_upper_triangular(const SparseMat<T, I>& A)
{
    // reimplementation of LDL_numeric in
    // https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/LDL/Source/ldl.c
    // see LDL_License.txt for license
    // we assume A has only the upper triangular part stored which simplifies the code from the original
    // additionally we assume that there are no duplicate entries present

    PIQP_TRACY_ZoneScopedN("piqp::LDLt::factorize_numeric_upper_triangular");

    const isize n = A.rows();
    const I* Ap = A.outerIndexPtr();
    const I* Ai = A.innerIndexPtr();
    const T* Ax = A.valuePtr();

    static_assert(!SparseMat<T, I>::IsRowMajor, "A has to be column major!");
    eigen_assert(n == L_cols.rows() - 1 && "symbolic factorization does not match!");

    const I* L_cols_ptr = L_cols.data();
    const I* L_ind_ptr = L_ind.data();
    T* L_vals_ptr = L_vals.data();
    I* L_nnz_ptr = L_nnz.data();
    T* D_ptr = D.data();
    T* y_ptr = work.y.data();
    T* yg_ptr = work.y_gather.data();
    const I* seg_ptr = row_seg_ptr.data();
    const I* seg_col = row_seg_col.data();
    const I* seg_len = row_seg_len.data();

    for (isize k = 0; k < n; k++)
    {
        y_ptr[k] = T(0);                   /* Y(0:k) is now all zero */
        L_nnz_ptr[k] = 0;                  /* count of nonzeros in column k of L */
        const isize p2 = Ap[k + 1];
        for (isize p = Ap[k]; p < p2; p++)
        {
            y_ptr[Ai[p]] = Ax[p];          /* scatter A(i,k) into Y */
        }

        /* compute numerical values of kth row of L using precomputed supernode segments */
        T dk = y_ptr[k];                   /* get D(k,k) and clear Y(k) */
        y_ptr[k] = T(0);

        const isize s_end = seg_ptr[k + 1];
        for (isize s = seg_ptr[k]; s < s_end; s++)
        {
            const isize i = seg_col[s];
            const isize b = seg_len[s];

            if (b == 1)
            {
                const T yi = y_ptr[i];
                y_ptr[i] = T(0);
                const isize p_start = L_cols_ptr[i];
                const isize p_end = p_start + L_nnz_ptr[i];
                for (isize p = p_start; p < p_end; p++)
                {
                    // force compiler to not use fma instruction
                    T tmp = L_vals_ptr[p] * yi;
                    y_ptr[L_ind_ptr[p]] -= tmp;
                }
                const T l_ki = yi / D_ptr[i];
                // force compiler to not use fma instruction
                T tmp = l_ki * yi;
                dk -= tmp;
                L_vals_ptr[p_end] = l_ki;
                L_nnz_ptr[i]++;
            }
            else
            {
                T* y_panel = y_ptr + i;

                // 1) Dense contiguous unit-lower triangle update on y[i .. i+b-1]
                for (isize t = 0; t < b - 1; )
                {
                    if (t + 4 <= b - 1)
                    {
                        const T* c0 = L_vals_ptr + L_cols_ptr[i + t];
                        const T* c1 = L_vals_ptr + L_cols_ptr[i + t + 1];
                        const T* c2 = L_vals_ptr + L_cols_ptr[i + t + 2];
                        const T* c3 = L_vals_ptr + L_cols_ptr[i + t + 3];
                        const T y0 = y_panel[t];
                        y_panel[t + 1] -= c0[0] * y0;
                        const T y1 = y_panel[t + 1];
                        y_panel[t + 2] -= c0[1] * y0;
                        y_panel[t + 2] -= c1[0] * y1;
                        const T y2 = y_panel[t + 2];
                        y_panel[t + 3] -= c0[2] * y0;
                        y_panel[t + 3] -= c1[1] * y1;
                        y_panel[t + 3] -= c2[0] * y2;
                        const T y3 = y_panel[t + 3];
                        const isize rem = b - (t + 4);
                        const T* v0 = c0 + 3;
                        const T* v1 = c1 + 2;
                        const T* v2 = c2 + 1;
                        const T* v3 = c3;
                        T* yd = y_panel + (t + 4);
                        for (isize q = 0; q < rem; q++)
                        {
                            T acc = yd[q];
                            T tmp0 = v0[q] * y0; acc -= tmp0;
                            T tmp1 = v1[q] * y1; acc -= tmp1;
                            T tmp2 = v2[q] * y2; acc -= tmp2;
                            T tmp3 = v3[q] * y3; acc -= tmp3;
                            yd[q] = acc;
                        }
                        t += 4;
                    }
                    else
                    {
                        const T yt = y_panel[t];
                        const T* vt = L_vals_ptr + L_cols_ptr[i + t];
                        const isize rem = b - 1 - t;
                        T* yd = y_panel + (t + 1);
                        for (isize q = 0; q < rem; q++)
                        {
                            T tmp = vt[q] * yt;
                            yd[q] -= tmp;
                        }
                        t++;
                    }
                }

                // 2) Shared tail update across columns i .. i+b-1 (identical strictly increasing indices)
                const isize tail_len = L_nnz_ptr[i + b - 1];
                if (tail_len > 0)
                {
                    const I* tail_ind = L_ind_ptr + L_cols_ptr[i + b - 1];
                    if (b >= 4 && tail_len >= 4)
                    {
                        for (isize q = 0; q < tail_len; q++)
                        {
                            yg_ptr[q] = y_ptr[tail_ind[q]];
                        }
                        isize t = 0;
                        for (; t + 4 <= b; t += 4)
                        {
                            const T y0 = y_panel[t];
                            const T y1 = y_panel[t + 1];
                            const T y2 = y_panel[t + 2];
                            const T y3 = y_panel[t + 3];
                            const T* v0 = L_vals_ptr + L_cols_ptr[i + t]     + (b - 1 - t);
                            const T* v1 = L_vals_ptr + L_cols_ptr[i + t + 1] + (b - 2 - t);
                            const T* v2 = L_vals_ptr + L_cols_ptr[i + t + 2] + (b - 3 - t);
                            const T* v3 = L_vals_ptr + L_cols_ptr[i + t + 3] + (b - 4 - t);
                            for (isize q = 0; q < tail_len; q++)
                            {
                                T acc = yg_ptr[q];
                                T tmp0 = v0[q] * y0; acc -= tmp0;
                                T tmp1 = v1[q] * y1; acc -= tmp1;
                                T tmp2 = v2[q] * y2; acc -= tmp2;
                                T tmp3 = v3[q] * y3; acc -= tmp3;
                                yg_ptr[q] = acc;
                            }
                        }
                        for (; t < b; t++)
                        {
                            const T yt = y_panel[t];
                            const T* vt = L_vals_ptr + L_cols_ptr[i + t] + (b - 1 - t);
                            for (isize q = 0; q < tail_len; q++)
                            {
                                T tmp = vt[q] * yt;
                                yg_ptr[q] -= tmp;
                            }
                        }
                        for (isize q = 0; q < tail_len; q++)
                        {
                            y_ptr[tail_ind[q]] = yg_ptr[q];
                        }
                    }
                    else if (b == 2)
                    {
                        const T y0 = y_panel[0];
                        const T y1 = y_panel[1];
                        const T* v0 = L_vals_ptr + L_cols_ptr[i] + 1;
                        const T* v1 = L_vals_ptr + L_cols_ptr[i + 1];
                        for (isize q = 0; q < tail_len; q++)
                        {
                            const isize r = tail_ind[q];
                            T acc = y_ptr[r];
                            T tmp0 = v0[q] * y0; acc -= tmp0;
                            T tmp1 = v1[q] * y1; acc -= tmp1;
                            y_ptr[r] = acc;
                        }
                    }
                    else if (b == 3)
                    {
                        const T y0 = y_panel[0];
                        const T y1 = y_panel[1];
                        const T y2 = y_panel[2];
                        const T* v0 = L_vals_ptr + L_cols_ptr[i] + 2;
                        const T* v1 = L_vals_ptr + L_cols_ptr[i + 1] + 1;
                        const T* v2 = L_vals_ptr + L_cols_ptr[i + 2];
                        for (isize q = 0; q < tail_len; q++)
                        {
                            const isize r = tail_ind[q];
                            T acc = y_ptr[r];
                            T tmp0 = v0[q] * y0; acc -= tmp0;
                            T tmp1 = v1[q] * y1; acc -= tmp1;
                            T tmp2 = v2[q] * y2; acc -= tmp2;
                            y_ptr[r] = acc;
                        }
                    }
                    else
                    {
                        for (isize t = 0; t < b; t++)
                        {
                            const T yt = y_panel[t];
                            const T* vt = L_vals_ptr + L_cols_ptr[i + t] + (b - 1 - t);
                            for (isize q = 0; q < tail_len; q++)
                            {
                                T tmp = vt[q] * yt;
                                y_ptr[tail_ind[q]] -= tmp;
                            }
                        }
                    }
                }

                // 3) Store L(k, i+t), update dk, clear y_panel[t], and increment column counts
                for (isize t = 0; t < b; t++)
                {
                    const isize col = i + t;
                    const T yt = y_panel[t];
                    y_panel[t] = T(0);
                    const T l_ki = yt / D_ptr[col];
                    // force compiler to not use fma instruction
                    T tmp = l_ki * yt;
                    dk -= tmp;
                    const isize p_end = L_cols_ptr[col] + L_nnz_ptr[col];
                    L_vals_ptr[p_end] = l_ki;
                    L_nnz_ptr[col]++;
                }
            }
        }

        D_ptr[k] = dk;
        if (dk == T(0)) return k;          /* failure, D(k,k) is zero */
    }

    D_inv.array() = D.array().inverse();

    return n; /* success, diagonal of D is all nonzero */
}

template<typename T, typename I>
void LDLt<T, I>::lsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::lsolve");

    const isize n = x.rows();
    eigen_assert(n == L_cols.rows() - 1 && "vector dimension missmatch!");
    const I* L_cols_ptr = L_cols.data();
    const I* L_ind_ptr = L_ind.data();
    const T* L_vals_ptr = L_vals.data();
    T* x_ptr = x.data();

    if (snode_starts.size() == 0 || snode_starts[snode_starts.size() - 1] != n)
    {
        for (isize j = 0; j < n; j++)
        {
            const isize p1 = L_cols_ptr[j];
            const isize p2 = L_cols_ptr[j + 1];
            if (p1 < p2)
            {
                const T xj = x_ptr[j];
                for (isize p = p1; p < p2; p++)
                {
                    x_ptr[L_ind_ptr[p]] -= L_vals_ptr[p] * xj;
                }
            }
        }
        return;
    }

    const isize num_sn = snode_starts.size() - 1;
    const I* sn_ptr = snode_starts.data();
    T* yg_ptr = work.y_gather.data();

    for (isize s = 0; s < num_sn; s++)
    {
        const isize i = sn_ptr[s];
        const isize b = sn_ptr[s + 1] - i;
        if (b == 1)
        {
            const isize p1 = L_cols_ptr[i];
            const isize p2 = L_cols_ptr[i + 1];
            if (p1 < p2)
            {
                const T xi = x_ptr[i];
                for (isize p = p1; p < p2; p++)
                {
                    x_ptr[L_ind_ptr[p]] -= L_vals_ptr[p] * xi;
                }
            }
        }
        else
        {
            T* x_panel = x_ptr + i;
            for (isize t = 0; t < b - 1; t++)
            {
                const T xt = x_panel[t];
                const T* vt = L_vals_ptr + L_cols_ptr[i + t];
                const isize rem = b - 1 - t;
                T* xd = x_panel + (t + 1);
                for (isize q = 0; q < rem; q++)
                {
                    xd[q] -= vt[q] * xt;
                }
            }
            const isize tail_start = L_cols_ptr[i + b - 1];
            const isize tail_len = L_cols_ptr[i + b] - tail_start;
            if (tail_len > 0)
            {
                const I* tail_ind = L_ind_ptr + tail_start;
                if (b >= 4 && tail_len >= 4)
                {
                    for (isize q = 0; q < tail_len; q++)
                    {
                        yg_ptr[q] = x_ptr[tail_ind[q]];
                    }
                    isize t = 0;
                    for (; t + 4 <= b; t += 4)
                    {
                        const T x0 = x_panel[t];
                        const T x1 = x_panel[t + 1];
                        const T x2 = x_panel[t + 2];
                        const T x3 = x_panel[t + 3];
                        const T* v0 = L_vals_ptr + L_cols_ptr[i + t]     + (b - 1 - t);
                        const T* v1 = L_vals_ptr + L_cols_ptr[i + t + 1] + (b - 2 - t);
                        const T* v2 = L_vals_ptr + L_cols_ptr[i + t + 2] + (b - 3 - t);
                        const T* v3 = L_vals_ptr + L_cols_ptr[i + t + 3] + (b - 4 - t);
                        for (isize q = 0; q < tail_len; q++)
                        {
                            T acc = yg_ptr[q];
                            acc -= v0[q] * x0;
                            acc -= v1[q] * x1;
                            acc -= v2[q] * x2;
                            acc -= v3[q] * x3;
                            yg_ptr[q] = acc;
                        }
                    }
                    for (; t < b; t++)
                    {
                        const T xt = x_panel[t];
                        const T* vt = L_vals_ptr + L_cols_ptr[i + t] + (b - 1 - t);
                        for (isize q = 0; q < tail_len; q++)
                        {
                            yg_ptr[q] -= vt[q] * xt;
                        }
                    }
                    for (isize q = 0; q < tail_len; q++)
                    {
                        x_ptr[tail_ind[q]] = yg_ptr[q];
                    }
                }
                else
                {
                    for (isize t = 0; t < b; t++)
                    {
                        const T xt = x_panel[t];
                        const T* vt = L_vals_ptr + L_cols_ptr[i + t] + (b - 1 - t);
                        for (isize q = 0; q < tail_len; q++)
                        {
                            x_ptr[tail_ind[q]] -= vt[q] * xt;
                        }
                    }
                }
            }
        }
    }
}

template<typename T, typename I>
void LDLt<T, I>::dsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::dsolve");

    PIQP_MAYBE_UNUSED isize n = x.rows();
    eigen_assert(n == D_inv.rows() && "vector dimension missmatch!");
    x.array() *= D_inv.array();
}

template<typename T, typename I>
void LDLt<T, I>::ltsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::ltsolve");

    const isize n = x.rows();
    eigen_assert(n == L_cols.rows() - 1 && "vector dimension missmatch!");
    const I* L_cols_ptr = L_cols.data();
    const I* L_ind_ptr = L_ind.data();
    const T* L_vals_ptr = L_vals.data();
    T* x_ptr = x.data();

    if (snode_starts.size() == 0 || snode_starts[snode_starts.size() - 1] != n)
    {
        for (isize j = n - 1; j >= 0; j--)
        {
            const isize p1 = L_cols_ptr[j];
            const isize p2 = L_cols_ptr[j + 1];
            if (p1 < p2)
            {
                T xj = x_ptr[j];
                for (isize p = p1; p < p2; p++)
                {
                    xj -= L_vals_ptr[p] * x_ptr[L_ind_ptr[p]];
                }
                x_ptr[j] = xj;
            }
        }
        return;
    }

    const isize num_sn = snode_starts.size() - 1;
    const I* sn_ptr = snode_starts.data();
    T* yg_ptr = work.y_gather.data();

    for (isize s = num_sn - 1; s >= 0; s--)
    {
        const isize i = sn_ptr[s];
        const isize b = sn_ptr[s + 1] - i;
        if (b == 1)
        {
            const isize p1 = L_cols_ptr[i];
            const isize p2 = L_cols_ptr[i + 1];
            if (p1 < p2)
            {
                T xi = x_ptr[i];
                for (isize p = p1; p < p2; p++)
                {
                    xi -= L_vals_ptr[p] * x_ptr[L_ind_ptr[p]];
                }
                x_ptr[i] = xi;
            }
        }
        else
        {
            T* x_panel = x_ptr + i;
            const isize tail_start = L_cols_ptr[i + b - 1];
            const isize tail_len = L_cols_ptr[i + b] - tail_start;
            if (tail_len > 0)
            {
                const I* tail_ind = L_ind_ptr + tail_start;
                if (b >= 4 && tail_len >= 4)
                {
                    for (isize q = 0; q < tail_len; q++)
                    {
                        yg_ptr[q] = x_ptr[tail_ind[q]];
                    }
                    isize t = b;
                    while (t >= 4)
                    {
                        t -= 4;
                        T a0 = x_panel[t];
                        T a1 = x_panel[t + 1];
                        T a2 = x_panel[t + 2];
                        T a3 = x_panel[t + 3];
                        const T* v0 = L_vals_ptr + L_cols_ptr[i + t]     + (b - 1 - t);
                        const T* v1 = L_vals_ptr + L_cols_ptr[i + t + 1] + (b - 2 - t);
                        const T* v2 = L_vals_ptr + L_cols_ptr[i + t + 2] + (b - 3 - t);
                        const T* v3 = L_vals_ptr + L_cols_ptr[i + t + 3] + (b - 4 - t);
                        for (isize q = 0; q < tail_len; q++)
                        {
                            const T xq = yg_ptr[q];
                            a0 -= v0[q] * xq;
                            a1 -= v1[q] * xq;
                            a2 -= v2[q] * xq;
                            a3 -= v3[q] * xq;
                        }
                        x_panel[t] = a0;
                        x_panel[t + 1] = a1;
                        x_panel[t + 2] = a2;
                        x_panel[t + 3] = a3;
                    }
                    while (t > 0)
                    {
                        t--;
                        T at = x_panel[t];
                        const T* vt = L_vals_ptr + L_cols_ptr[i + t] + (b - 1 - t);
                        for (isize q = 0; q < tail_len; q++)
                        {
                            at -= vt[q] * yg_ptr[q];
                        }
                        x_panel[t] = at;
                    }
                }
                else
                {
                    for (isize t = b - 1; t >= 0; t--)
                    {
                        T at = x_panel[t];
                        const T* vt = L_vals_ptr + L_cols_ptr[i + t] + (b - 1 - t);
                        for (isize q = 0; q < tail_len; q++)
                        {
                            at -= vt[q] * x_ptr[tail_ind[q]];
                        }
                        x_panel[t] = at;
                    }
                }
            }

            // Solve b x b contiguous unit-upper triangle backward
            for (isize t = b - 2; t >= 0; t--)
            {
                T at = x_panel[t];
                const T* vt = L_vals_ptr + L_cols_ptr[i + t];
                const T* xd = x_panel + (t + 1);
                const isize rem = b - 1 - t;
                for (isize q = 0; q < rem; q++)
                {
                    at -= vt[q] * xd[q];
                }
                x_panel[t] = at;
            }
        }
    }
}

template<typename T, typename I>
void LDLt<T, I>::solve_inplace(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::solve_inplace");
    lsolve(x);
    dsolve(x);
    ltsolve(x);
}

} // namespace sparse

} // namespace piqp

#endif //PIQP_SPARSE_LDLT_TPP
