// This file is part of PIQP.
//
// Copyright (c) 2023 EPFL
// Copyright (c) 2022 INRIA
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#define PIQP_EIGEN_CHECK_MALLOC

#include "piqp/piqp.hpp"
#include "piqp/sparse/ldlt.hpp"
#include "piqp/utils/random_utils.hpp"

#include "gtest/gtest.h"

using namespace piqp;
using namespace piqp::sparse;

using T = double;
using I = int;

TEST(SparseLDLT, Symbolic)
{
    isize dim = 10;
    T sparsity_factor = 0.5;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);
}

TEST(SparseLDLT, Numeric)
{
    isize dim = 10;
    T sparsity_factor = 0.5;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    isize n = ldlt.factorize_numeric_upper_triangular(P);
    PIQP_EIGEN_MALLOC_ALLOWED();

    EXPECT_EQ(dim, n);
}

TEST(SparseLDLT, Solve)
{
    isize dim = 10;
    T sparsity_factor = 0.5;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    isize n = ldlt.factorize_numeric_upper_triangular(P);
    PIQP_EIGEN_MALLOC_ALLOWED();

    EXPECT_EQ(dim, n);

    Vec<T> b = rand::vector_rand<T>(dim);
    Vec<T> x = b;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    ldlt.solve_inplace(x);
    PIQP_EIGEN_MALLOC_ALLOWED();

    SparseMat<T, I> PT = P.transpose();
    SparseMat<T, I> P_full = P + PT;
    P_full.diagonal().array() -= P.diagonal().array();

    EXPECT_TRUE(b.isApprox(P_full * x, 1e-8));
}


TEST(SparseLDLT, SupernodeWidthsAndTails)
{
    // Exercise supernode widths b = 1, 2, 3, 4, 5, 7, 8, 12 coupled to tail lengths 0, 1, 2, 3, 4, 7.
    const isize block_widths[] = {1, 2, 3, 4, 5, 7, 8, 12};
    const isize tail_lens[] = {0, 1, 2, 3, 4, 7};

    for (isize bw : block_widths)
    {
        for (isize tl : tail_lens)
        {
            const isize n = bw + tl;
            std::vector<Eigen::Triplet<T, I>> triplets;
            // Dense upper triangle on [0..bw-1] plus coupling to tail [bw..n-1]
            for (isize j = 0; j < n; j++)
            {
                triplets.emplace_back(I(j), I(j), T(n + 5) + T(0.25) * T(j));
            }
            for (isize j = 0; j < bw; j++)
            {
                for (isize i = 0; i < j; i++)
                {
                    triplets.emplace_back(I(i), I(j), T(0.15) * T(((i + 2 * j) % 7) - 3));
                }
            }
            for (isize j = bw; j < n; j++)
            {
                for (isize i = 0; i < bw; i++)
                {
                    triplets.emplace_back(I(i), I(j), T(0.1) * T(((3 * i + j) % 5) - 2));
                }
                for (isize i = bw; i < j; i++)
                {
                    triplets.emplace_back(I(i), I(j), T(0.08) * T(((i + j) % 5) - 2));
                }
            }

            SparseMat<T, I> P(n, n);
            P.setFromTriplets(triplets.begin(), triplets.end());
            P.makeCompressed();

            LDLt<T, I> ldlt;
            ldlt.factorize_symbolic_upper_triangular(P);
            if (bw >= 4)
            {
                EXPECT_GE(ldlt.snode_starts.size(), 2);
                EXPECT_GE(ldlt.snode_starts[1] - ldlt.snode_starts[0], bw);
            }

            PIQP_EIGEN_MALLOC_NOT_ALLOWED();
            isize status = ldlt.factorize_numeric_upper_triangular(P);
            PIQP_EIGEN_MALLOC_ALLOWED();
            ASSERT_EQ(status, n);

            Vec<T> b(n);
            for (isize i = 0; i < n; i++)
            {
                b[i] = T(i + 1) * T(0.37) - T(0.5) * T(i % 3);
            }
            Vec<T> x = b;

            PIQP_EIGEN_MALLOC_NOT_ALLOWED();
            ldlt.solve_inplace(x);
            PIQP_EIGEN_MALLOC_ALLOWED();

            SparseMat<T, I> PT = P.transpose();
            SparseMat<T, I> P_full = P + PT;
            P_full.diagonal().array() -= P.diagonal().array();
            EXPECT_TRUE(b.isApprox(P_full * x, 1e-10));
        }
    }
}

TEST(SparseLDLT, EmptyDiagonalAndSingularRetry)
{
    // 0x0 empty matrix
    {
        SparseMat<T, I> P(0, 0);
        P.makeCompressed();
        LDLt<T, I> ldlt;
        ldlt.factorize_symbolic_upper_triangular(P);
        PIQP_EIGEN_MALLOC_NOT_ALLOWED();
        EXPECT_EQ(ldlt.factorize_numeric_upper_triangular(P), 0);
        Vec<T> x(0);
        ldlt.solve_inplace(x);
        PIQP_EIGEN_MALLOC_ALLOWED();
    }

    // Pure diagonal matrix (nnz(L) == 0)
    {
        const isize n = 6;
        SparseMat<T, I> P(n, n);
        for (isize i = 0; i < n; i++) P.insert(i, i) = T(i + 2);
        P.makeCompressed();

        LDLt<T, I> ldlt;
        ldlt.factorize_symbolic_upper_triangular(P);
        PIQP_EIGEN_MALLOC_NOT_ALLOWED();
        EXPECT_EQ(ldlt.factorize_numeric_upper_triangular(P), n);
        Vec<T> b = Vec<T>::LinSpaced(n, T(-2.0), T(3.0));
        Vec<T> x = b;
        ldlt.solve_inplace(x);
        PIQP_EIGEN_MALLOC_ALLOWED();
        EXPECT_TRUE(b.isApprox(P * x, 1e-12));
    }

    // Zero pivot triggers early return at exact failing column; repairing diagonal succeeds cleanly.
    {
        const isize n = 10;
        std::vector<Eigen::Triplet<T, I>> trips;
        for (isize j = 0; j < n; j++)
        {
            for (isize i = 0; i < j; i++)
            {
                trips.emplace_back(I(i), I(j), T(1.0));
            }
            // Make column 5 cancel to zero pivot after supernode [0..4] elimination:
            // With all off-diagonals = 1 and diag[0..4] = 2, D[5] = diag[5] - sum_{i<5} L(5,i)^2 D[i].
            trips.emplace_back(I(j), I(j), j == 5 ? T(0.0) : T(20.0));
        }
        SparseMat<T, I> P(n, n);
        P.setFromTriplets(trips.begin(), trips.end());
        P.makeCompressed();

        // Set exact pivot cancellation at col 5 using first factorization on modified diagonal
        LDLt<T, I> ldlt;
        ldlt.factorize_symbolic_upper_triangular(P);
        // Set col 0..4 entries on row 5 to 0 so D[5] == P(5,5) == 0 -> exact zero pivot at k = 5
        for (isize k = P.outerIndexPtr()[5]; k < P.outerIndexPtr()[6]; k++)
        {
            P.valuePtr()[k] = T(0.0);
        }
        PIQP_EIGEN_MALLOC_NOT_ALLOWED();
        isize fail_col = ldlt.factorize_numeric_upper_triangular(P);
        PIQP_EIGEN_MALLOC_ALLOWED();
        EXPECT_EQ(fail_col, 5);

        // Repair diagonal at col 5 and re-factorize without re-running symbolic
        for (isize k = P.outerIndexPtr()[5]; k < P.outerIndexPtr()[6]; k++)
        {
            P.valuePtr()[k] = (P.innerIndexPtr()[k] == 5) ? T(20.0) : T(1.0);
        }
        PIQP_EIGEN_MALLOC_NOT_ALLOWED();
        EXPECT_EQ(ldlt.factorize_numeric_upper_triangular(P), n);
        Vec<T> b = Vec<T>::LinSpaced(n, T(1.0), T(10.0));
        Vec<T> x = b;
        ldlt.solve_inplace(x);
        PIQP_EIGEN_MALLOC_ALLOWED();

        SparseMat<T, I> PT = P.transpose();
        SparseMat<T, I> P_full = P + PT;
        P_full.diagonal().array() -= P.diagonal().array();
        EXPECT_TRUE(b.isApprox(P_full * x, 1e-10));
    }

    // Direct manual L_cols/L_ind/L_vals construction without symbolic (tests scalar fallback)
    {
        LDLt<T, I> ldlt;
        ldlt.L_cols.resize(4);
        ldlt.L_cols << 0, 2, 3, 3;
        ldlt.L_ind.resize(3);
        ldlt.L_ind << 1, 2, 2;
        ldlt.L_vals.resize(3);
        ldlt.L_vals << T(0.5), T(-0.25), T(0.75);
        ldlt.D.resize(3);
        ldlt.D << T(2.0), T(4.0), T(5.0);
        ldlt.D_inv.array() = ldlt.D.array().inverse();

        Vec<T> b(3);
        b << T(1.0), T(-2.0), T(3.0);
        Vec<T> x = b;
        PIQP_EIGEN_MALLOC_NOT_ALLOWED();
        ldlt.solve_inplace(x);
        PIQP_EIGEN_MALLOC_ALLOWED();

        Eigen::Matrix<T, 3, 3> L = Eigen::Matrix<T, 3, 3>::Identity();
        L(1, 0) = T(0.5);
        L(2, 0) = T(-0.25);
        L(2, 1) = T(0.75);
        Eigen::Matrix<T, 3, 3> A_full = L * ldlt.D.asDiagonal() * L.transpose();
        EXPECT_TRUE(b.isApprox(A_full * x, 1e-12));
    }
}

TEST(SparseLDLT, NonSupernodeConsecutiveEtreeNotMerged)
{
    // etree[0] == 1, but col 1 connects to row 3 while col 0 does not -> L_nnz[0] == 1, L_nnz[1] == 2.
    // Must NOT merge col 0 and col 1 into a supernode (L_nnz[0] != L_nnz[1] + 1).
    const isize n = 5;
    std::vector<Eigen::Triplet<T, I>> trips = {
        {0, 0, T(10.0)}, {0, 1, T(1.0)},
        {1, 1, T(10.0)}, {1, 2, T(1.0)}, {1, 3, T(1.5)},
        {2, 2, T(10.0)}, {2, 4, T(0.5)},
        {3, 3, T(10.0)}, {3, 4, T(1.2)},
        {4, 4, T(10.0)}
    };
    SparseMat<T, I> P(n, n);
    P.setFromTriplets(trips.begin(), trips.end());
    P.makeCompressed();

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);
    EXPECT_EQ(ldlt.etree[0], 1);
    EXPECT_EQ(ldlt.snode_starts[1] - ldlt.snode_starts[0], 1);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    ASSERT_EQ(ldlt.factorize_numeric_upper_triangular(P), n);
    Vec<T> b(n);
    b << T(1.0), T(-2.0), T(3.0), T(-4.0), T(5.0);
    Vec<T> x = b;
    ldlt.solve_inplace(x);
    PIQP_EIGEN_MALLOC_ALLOWED();

    SparseMat<T, I> PT = P.transpose();
    SparseMat<T, I> P_full = P + PT;
    P_full.diagonal().array() -= P.diagonal().array();
    EXPECT_TRUE(b.isApprox(P_full * x, 1e-12));
}
