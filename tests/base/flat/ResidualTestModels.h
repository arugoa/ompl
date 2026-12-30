/*
 * BSD 3-Clause License
 *
 * Copyright (c) 2026, flask_residual contributors
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/* Author: arugoa */

#ifndef OMPL_TESTS_BASE_FLAT_RESIDUAL_TEST_MODELS_
#define OMPL_TESTS_BASE_FLAT_RESIDUAL_TEST_MODELS_

#include <Eigen/Core>
#include <cmath>

namespace
{
    /** \brief A dimensionless linear normal form used only for numerical regression tests. */
    struct LinearResidualModel
    {
        static constexpr int OUTPUT_DIMENSION = 1;
        static constexpr int OUTPUT_ORDER = 2;
        static constexpr int RESIDUAL_DIMENSION = 2;
        static constexpr int INPUT_DIMENSION = 1;
        static constexpr bool IS_AFFINE = true;

        /** \brief Exercise fail-closed handling of an invalid analytical chart. */
        bool throwOnValidity = false;
        template <class Scalar>
        Eigen::Matrix<Scalar, 2, 1> rate(const Eigen::Matrix<Scalar, 1, 2> &eta, const Eigen::Matrix<Scalar, 1, 1> &v,
                                         const Eigen::Matrix<Scalar, 2, 1> &r) const
        {
            Eigen::Matrix<Scalar, 2, 1> out;
            out << r[1], eta[0] - .4 * r[0] - .2 * r[1] + .3 * v[0];
            return out;
        }
        bool isStateValid(const Eigen::Matrix<double, 1, 2> &eta, const Eigen::Vector2d &r) const
        {
            return eta.allFinite() && r.allFinite();
        }
        bool isValid(const Eigen::Matrix<double, 1, 2> &eta, const Eigen::Matrix<double, 1, 1> &v,
                     const Eigen::Vector2d &r) const
        {
            if (throwOnValidity)
                throw std::domain_error("Invalid analytical chart");
            return isStateValid(eta, r) && v.allFinite() && std::abs(v[0]) <= 10.;
        }
        void encode(const Eigen::Vector4d &x, Eigen::Matrix<double, 1, 2> &eta, Eigen::Vector2d &r) const
        {
            eta << x[0], x[1];
            r = x.tail<2>();
        }
        double control(const Eigen::Matrix<double, 1, 2> &, const Eigen::Matrix<double, 1, 1> &v,
                       const Eigen::Vector2d &) const
        {
            return v[0];
        }
        Eigen::Vector4d dynamics(const Eigen::Vector4d &x, double u) const
        {
            return {x[1], u, x[3], x[0] - .4 * x[2] - .2 * x[3] + .3 * u};
        }
        bool isControlValid(const Eigen::Matrix<double, 1, 1> &u) const
        {
            return u.allFinite() && std::abs(u[0]) <= 10.;
        }
    };

    /** \brief Smooth nonlinear residual with a known feasible output family. */
    struct NonlinearResidualModel : LinearResidualModel
    {
        static constexpr bool IS_AFFINE = false;
        template <class Scalar>
        Eigen::Matrix<Scalar, 2, 1> rate(const Eigen::Matrix<Scalar, 1, 2> &eta, const Eigen::Matrix<Scalar, 1, 1> &v,
                                         const Eigen::Matrix<Scalar, 2, 1> &r) const
        {
            using std::sin;
            Eigen::Matrix<Scalar, 2, 1> out;
            out << r[1], sin(eta[0]) - .4 * r[0] + .1 * r[0] * r[0] - .2 * r[1] + .3 * v[0];
            return out;
        }
    };

    /** \brief An unactuated invariant used to test rank-deficient endpoint rejection. */
    struct InvariantResidualModel
    {
        static constexpr int OUTPUT_DIMENSION = 1, OUTPUT_ORDER = 2, RESIDUAL_DIMENSION = 1;
        static constexpr bool IS_AFFINE = true;
        template <class Scalar>
        Eigen::Matrix<Scalar, 1, 1> rate(const Eigen::Matrix<Scalar, 1, 2> &, const Eigen::Matrix<Scalar, 1, 1> &,
                                         const Eigen::Matrix<Scalar, 1, 1> &) const
        {
            return Eigen::Matrix<Scalar, 1, 1>::Zero();
        }
        bool isValid(const Eigen::Matrix<double, 1, 2> &, const Eigen::Matrix<double, 1, 1> &,
                     const Eigen::Matrix<double, 1, 1> &) const
        {
            return true;
        }
    };

    /** \brief Fully flat output chains for endpoint-jet tests at multiple orders. */
    template <int Order>
    struct FlatTestModel
    {
        static constexpr int OUTPUT_DIMENSION = 1, OUTPUT_ORDER = Order, RESIDUAL_DIMENSION = 0;
        static constexpr bool IS_AFFINE = true;
        template <class Scalar>
        Eigen::Matrix<Scalar, 0, 1> rate(const Eigen::Matrix<Scalar, 1, Order> &, const Eigen::Matrix<Scalar, 1, 1> &,
                                         const Eigen::Matrix<Scalar, 0, 1> &) const
        {
            return {};
        }
        bool isValid(const Eigen::Matrix<double, 1, Order> &, const Eigen::Matrix<double, 1, 1> &,
                     const Eigen::Matrix<double, 0, 1> &) const
        {
            return true;
        }
    };
    /** \brief A nonlinear endpoint constraint with an independently computable finite-basis optimum. */
    struct SquaredResidualModel
    {
        static constexpr int OUTPUT_DIMENSION = 1, OUTPUT_ORDER = 1, RESIDUAL_DIMENSION = 1;
        static constexpr bool IS_AFFINE = false;
        template <class Scalar>
        Eigen::Matrix<Scalar, 1, 1> rate(const Eigen::Matrix<Scalar, 1, 1> &eta, const Eigen::Matrix<Scalar, 1, 1> &,
                                         const Eigen::Matrix<Scalar, 1, 1> &) const
        {
            Eigen::Matrix<Scalar, 1, 1> result;
            result[0] = eta[0] * eta[0];
            return result;
        }
        bool isValid(const Eigen::Matrix<double, 1, 1> &eta, const Eigen::Matrix<double, 1, 1> &v,
                     const Eigen::Matrix<double, 1, 1> &r) const
        {
            return eta.allFinite() && v.allFinite() && r.allFinite();
        }
    };
}  // namespace
#endif
