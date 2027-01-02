// This file is part of PIQP.
//
// Copyright (c) 2023 EPFL
// Copyright (c) 2022 INRIA
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#define PIQP_EIGEN_CHECK_MALLOC

#include "piqp/piqp.hpp"
#include "piqp/sparse/kkt.hpp"
#include "piqp/utils/random_utils.hpp"

#include "gtest/gtest.h"
#include "utils.hpp"

using namespace piqp;
using namespace piqp::sparse;

using T = double;
using I = int;

template<int Mode_, KKTSolver solver_>
struct KKTModeWrapper
{
    enum {
        Mode = Mode_
    };
    KKTSolver solver = solver_;
};

using kkt_types = testing::Types<KKTModeWrapper<KKTMode::KKT_FULL, KKTSolver::sparse_ldlt>,
                                 KKTModeWrapper<KKTMode::KKT_EQ_ELIMINATED, KKTSolver::sparse_ldlt_eq_cond>,
                                 KKTModeWrapper<KKTMode::KKT_INEQ_ELIMINATED, KKTSolver::sparse_ldlt_ineq_cond>,
                                 KKTModeWrapper<KKTMode::KKT_ALL_ELIMINATED, KKTSolver::sparse_ldlt_cond>>;
template <typename T>
class SparseKKTTest : public ::testing::Test {};
TYPED_TEST_SUITE(SparseKKTTest, kkt_types);

TYPED_TEST(SparseKKTTest, UpdateData)
{
    isize dim = 10;
    isize n_eq = 8;
    isize n_ineq = 9;
    T sparsity_factor = 0.2;

    Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);
    Data<T, I> data(qp_model);

    // make sure P_utri has not complete diagonal filled
    data.P_utri.coeffRef(1, 1) = 0;
    data.P_utri.prune(0.0);

    T rho = 0.9;
    T delta = 1.2;
    Vec<T> x_reg(dim); x_reg.setConstant(rho);
    Vec<T> z_reg(n_ineq); z_reg.setConstant(1 + delta);

    KKT<T, I, TypeParam::Mode> kkt(data);
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.update_scalings_and_factor(data, delta, x_reg, z_reg);
    PIQP_EIGEN_MALLOC_ALLOWED();

    // update data
    Eigen::Map<Vec<T>>(data.P_utri.valuePtr(), data.P_utri.nonZeros()) = rand::vector_rand<T>(data.P_utri.nonZeros());
    Eigen::Map<Vec<T>>(data.AT.valuePtr(), data.AT.nonZeros()) = rand::vector_rand<T>(data.AT.nonZeros());
    Eigen::Map<Vec<T>>(data.GT.valuePtr(), data.GT.nonZeros()) = rand::vector_rand<T>(data.GT.nonZeros());
    int update_options = KKTUpdateOptions::KKT_UPDATE_P | KKTUpdateOptions::KKT_UPDATE_A | KKTUpdateOptions::KKT_UPDATE_G;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.update_data(data, update_options);
    kkt.update_scalings_and_factor(data, delta, x_reg, z_reg);
    PIQP_EIGEN_MALLOC_ALLOWED();

    // assert PKPt matrix is upper triangular
    SparseMat<T, I> PKPt_upper = kkt.internal_kkt_mat().template triangularView<Eigen::Upper>();
    assert_sparse_matrices_equal(kkt.internal_kkt_mat(), PKPt_upper);

    KKT<T, I, TypeParam::Mode> kkt2(data);
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt2.update_scalings_and_factor(data, delta, x_reg, z_reg);
    PIQP_EIGEN_MALLOC_ALLOWED();

    // assert update was correct, i.e. it's the same as a freshly initialized one
    EXPECT_TRUE(kkt.internal_kkt_mat().isApprox(kkt2.internal_kkt_mat(), 1e-8));
}

TYPED_TEST(SparseKKTTest, FactorizeSolve)
{
    isize dim = 20;
    isize n_eq = 8;
    isize n_ineq = 9;
    T sparsity_factor = 0.2;

    Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);
    Data<T, I> data(qp_model);
    Settings<T> settings;
    settings.kkt_solver = TypeParam().solver;

    T rho = 0.9;
    T delta = 1.2;
    Variables<T> scaling; scaling.resize(dim, n_eq, n_ineq);
    scaling.s_l.setConstant(1);
    scaling.s_u.setConstant(1);
    scaling.s_bl.setConstant(1);
    scaling.s_bu.setConstant(1);
    scaling.z_l.setConstant(1);
    scaling.z_u.setConstant(1);
    scaling.z_bl.setConstant(1);
    scaling.z_bu.setConstant(1);

    KKTSystem<T, I, PIQP_SPARSE> kkt;
    kkt.init(data, settings);
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.update_scalings_and_factor(data, settings, false, rho, delta, scaling);
    PIQP_EIGEN_MALLOC_ALLOWED();

    Variables<T> rhs;
    rhs.x = rand::vector_rand<T>(dim);
    rhs.y = rand::vector_rand<T>(n_eq);
    rhs.z_l = rand::vector_rand<T>(n_ineq);
    rhs.z_u = rand::vector_rand<T>(n_ineq);
    rhs.z_bl = rand::vector_rand<T>(dim);
    rhs.z_bu = rand::vector_rand<T>(dim);
    rhs.s_l = rand::vector_rand<T>(n_ineq);
    rhs.s_u = rand::vector_rand<T>(n_ineq);
    rhs.s_bl = rand::vector_rand<T>(dim);
    rhs.s_bu = rand::vector_rand<T>(dim);

    Variables<T> lhs;
    lhs.resize(dim, n_eq, n_ineq);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.solve(data, settings, rhs, lhs);
    PIQP_EIGEN_MALLOC_ALLOWED();

    Variables<T> rhs_sol;
    rhs_sol.resize(dim, n_eq, n_ineq);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.mul(data, lhs, rhs_sol);
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_TRUE(rhs.x.isApprox(rhs_sol.x, 1e-8));
    ASSERT_TRUE(rhs.y.isApprox(rhs_sol.y, 1e-8));
    ASSERT_TRUE(rhs.z_bl.head(data.n_x_l).isApprox(rhs_sol.z_bl.head(data.n_x_l), 1e-8));
    ASSERT_TRUE(rhs.z_bu.head(data.n_x_u).isApprox(rhs_sol.z_bu.head(data.n_x_u), 1e-8));
    ASSERT_TRUE(rhs.s_bl.head(data.n_x_l).isApprox(rhs_sol.s_bl.head(data.n_x_l), 1e-8));
    ASSERT_TRUE(rhs.s_bu.head(data.n_x_u).isApprox(rhs_sol.s_bu.head(data.n_x_u), 1e-8));
    for (isize i = 0; i < data.n_h_l; i++)
    {
        Eigen::Index idx = data.h_l_idx(i);
        ASSERT_NEAR(rhs.z_l(idx), rhs_sol.z_l(idx), 1e-8);
        ASSERT_NEAR(rhs.s_l(idx), rhs_sol.s_l(idx), 1e-8);
    }
    for (isize i = 0; i < data.n_h_u; i++)
    {
        Eigen::Index idx = data.h_u_idx(i);
        ASSERT_NEAR(rhs.z_u(idx), rhs_sol.z_u(idx), 1e-8);
        ASSERT_NEAR(rhs.s_u(idx), rhs_sol.s_u(idx), 1e-8);
    }
}

TYPED_TEST(SparseKKTTest, FusedSpMVMatchesEigenReference)
{
    const isize dim = 24;
    const isize n_eq = 11;
    const isize n_ineq = 13;
    const T sparsity_factor = 0.25;

    Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);
    Data<T, I> data(qp_model);
    // Remove one diagonal entry of P_utri to cover columns without a diagonal element
    data.P_utri.coeffRef(3, 3) = T(0);
    data.P_utri.prune(T(0));

    KKT<T, I, TypeParam::Mode> kkt(data);

    Vec<T> xn = rand::vector_rand<T>(dim);
    Vec<T> yt = rand::vector_rand<T>(n_eq);
    Vec<T> zt_in = rand::vector_rand<T>(n_ineq);
    // Mix zero and nonzero entries in xt to exercise both branches of eval_dual_spmv_csc
    yt(0) = T(0);
    yt(n_eq / 2) = T(0);
    zt_in.setZero();

    Vec<T> zp(dim), zn_a(n_eq), zt_a(dim), zn_g(n_ineq), zt_g(dim);
    const T alpha_p = T(-1.25);
    const T alpha_n = T(-0.75);
    const T alpha_t = T(1.5);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.eval_P_x(data, alpha_p, xn, zp);
    kkt.eval_A_xn_and_AT_xt(data, alpha_n, alpha_t, xn, yt, zn_a, zt_a);
    kkt.eval_G_xn_and_GT_xt(data, alpha_n, alpha_t, xn, zt_in, zn_g, zt_g);
    PIQP_EIGEN_MALLOC_ALLOWED();

    Vec<T> ref_zp = alpha_p * data.P_utri * xn;
    ref_zp += alpha_p * data.P_utri.transpose().template triangularView<Eigen::StrictlyLower>() * xn;
    Vec<T> ref_zn_a = alpha_n * data.AT.transpose() * xn;
    Vec<T> ref_zt_a = alpha_t * data.AT * yt;
    Vec<T> ref_zn_g = alpha_n * data.GT.transpose() * xn;
    Vec<T> ref_zt_g = alpha_t * data.GT * zt_in;

    EXPECT_TRUE(zp.isApprox(ref_zp, 1e-12));
    EXPECT_TRUE(zn_a.isApprox(ref_zn_a, 1e-12));
    EXPECT_TRUE(zt_a.isApprox(ref_zt_a, 1e-12));
    EXPECT_TRUE(zn_g.isApprox(ref_zn_g, 1e-12));
    EXPECT_TRUE(zt_g.isApprox(ref_zt_g, 1e-12));

    // Also test alpha_t = 0 and empty constraint matrices (p = 0, m = 0)
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt.eval_A_xn_and_AT_xt(data, alpha_n, T(0), xn, yt, zn_a, zt_a);
    PIQP_EIGEN_MALLOC_ALLOWED();
    EXPECT_TRUE(zn_a.isApprox(ref_zn_a, 1e-12));
    EXPECT_EQ(zt_a.template lpNorm<Eigen::Infinity>(), T(0));
}
