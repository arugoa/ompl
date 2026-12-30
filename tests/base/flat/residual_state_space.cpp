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

#define BOOST_TEST_MODULE ResidualStateSpace
#include <boost/test/unit_test.hpp>
#include "ompl/base/spaces/flat/ResidualStateSpace.h"
#include "ompl/base/ProjectionEvaluator.h"
#include "ompl/geometric/SimpleSetup.h"
#include "ompl/geometric/planners/rrt/RRTConnect.h"
#include "ResidualTestModels.h"

namespace ob = ompl::base;
namespace residual = ompl::base::residual;
using Space = ob::ResidualStateSpace<LinearResidualModel>;
using Solver = residual::Steering<LinearResidualModel>;

namespace
{
    /** \brief Deterministic endpoint sampling isolates planner/validator integration in this test. */
    class EndpointSampler : public ob::StateSampler
    {
    public:
        EndpointSampler(const ob::StateSpace *space, const Space::Vector &goal) : StateSampler(space), goal_(goal)
        {
        }
        void sampleUniform(ob::State *out) override
        {
            Space::write(goal_, out);
        }
        void sampleUniformNear(ob::State *out, const ob::State *, double) override
        {
            sampleUniform(out);
        }
        void sampleGaussian(ob::State *out, const ob::State *, double) override
        {
            sampleUniform(out);
        }

    private:
        Space::Vector goal_;
    };

    residual::SteeringOptions settings()
    {
        residual::SteeringOptions options;
        options.integration = residual::Integration::RK4;
        options.verifyGrid = true;
        return options;
    }
}  // namespace

BOOST_AUTO_TEST_CASE(OrdinaryRRTConnectAndContinuousResidualCarry)
{
    const auto options = settings();
    Solver solver({}, 1., options);
    Solver::Eta a = Solver::Eta::Zero(), b = a;
    b[0] = .1;
    const auto r = Solver::Residual::Zero().eval();
    const auto target = solver.rollout(solver.curve(a, b, Solver::Coeff::Constant(.1)), r, options.steps).back();
    const auto startValue = Space::pack(a, r), goalValue = Space::pack(b, target);
    auto space = std::make_shared<Space>(LinearResidualModel{}, std::vector<double>{1.}, options);
    ob::RealVectorBounds bounds(Space::DIMENSION);
    bounds.setLow(-2.);
    bounds.setHigh(2.);
    space->setBounds(bounds);
    space->setup();
    // Preserve inferred cells before the deterministic planner sampler is installed.
    const auto projection = space->getDefaultProjection();
    projection->setCellSizes(projection->getCellSizes());
    space->setStateSamplerAllocator([goalValue](const ob::StateSpace *owner)
                                    { return std::make_shared<EndpointSampler>(owner, goalValue); });
    ompl::geometric::SimpleSetup setup(space);
    auto si = setup.getSpaceInformation();
    setup.setStateValidityChecker([space](const ob::State *state) { return space->isStateValid(state); });
    si->setMotionValidator(std::make_shared<ob::ResidualMotionValidator<Space>>(si));
    ob::ScopedState<> start(space), goal(space), middle(space);
    Space::write(startValue, start.get());
    Space::write(goalValue, goal.get());
    setup.setStartAndGoalStates(start, goal);
    setup.setPlanner(std::make_shared<ompl::geometric::RRTConnect>(si, false));
    BOOST_CHECK(setup.solve(1.) == ob::PlannerStatus::EXACT_SOLUTION);
    const auto &path = setup.getSolutionPath().getStates();
    const std::vector<const ob::State *> states(path.begin(), path.end());
    const auto qualified = space->validatePath(states, [si](const ob::State *state) { return si->isValid(state); });
    BOOST_REQUIRE(qualified);
    BOOST_REQUIRE(!qualified->empty());
    for (std::size_t i = 1; i < qualified->size(); ++i)
        BOOST_CHECK_EQUAL(((*qualified)[i].source - (*qualified)[i - 1].residual.back()).norm(), 0.);
    BOOST_CHECK(si->checkMotion(goal.get(), goal.get()));
    const auto repeatedGoal = space->validatePath({start.get(), goal.get(), goal.get()});
    BOOST_REQUIRE(repeatedGoal);
    BOOST_CHECK_EQUAL(repeatedGoal->size(), 1u);
    const auto identity =
        space->validatePath({goal.get()}, [si](const ob::State *state) { return si->isValid(state); });
    BOOST_REQUIRE(identity);
    BOOST_CHECK(identity->empty());
    const auto motion = space->steer(start.get(), goal.get());
    BOOST_REQUIRE(motion);
    space->interpolate(*motion, .5, middle.get());
    const auto value = Space::read(middle.get());
    BOOST_CHECK_GT((value.tail<2>() - .5 * target).norm(), 1e-5);
    BOOST_CHECK(space->isStateValid(middle.get()));
    BOOST_CHECK(!space->hasSymmetricInterpolate());
}

BOOST_AUTO_TEST_CASE(InstalledStateCheckerRejectsInteriorAndReportsLastValid)
{
    const auto options = settings();
    Solver solver({}, 1., options);
    Solver::Eta a = Solver::Eta::Zero(), b = a;
    b[0] = .1;
    const auto r = Solver::Residual::Zero().eval();
    const auto target = solver.rollout(solver.curve(a, b, Solver::Coeff::Zero()), r, options.steps).back();
    auto space = std::make_shared<Space>(LinearResidualModel{}, std::vector<double>{1.}, options);
    ob::RealVectorBounds bounds(Space::DIMENSION);
    bounds.setLow(-2.);
    bounds.setHigh(2.);
    space->setBounds(bounds);
    auto si = std::make_shared<ob::SpaceInformation>(space);
    si->setStateValidityChecker(
        [space](const ob::State *state)
        {
            const double position = Space::read(state)[0];
            return space->isStateValid(state) && !(position > .04 && position < .06);
        });
    auto validator = std::make_shared<ob::ResidualMotionValidator<Space>>(si);
    si->setMotionValidator(validator);
    si->setup();
    ob::ScopedState<> start(space), goal(space), last(space);
    Space::write(Space::pack(a, r), start.get());
    Space::write(Space::pack(b, target), goal.get());
    BOOST_REQUIRE(si->isValid(start.get()) && si->isValid(goal.get()));
    BOOST_REQUIRE(space->steer(start.get(), goal.get()));
    std::pair<ob::State *, double> lastValid{last.get(), -1.};
    BOOST_CHECK(!validator->checkMotion(start.get(), goal.get(), lastValid));
    BOOST_CHECK_EQUAL(lastValid.second, 0.);
    BOOST_CHECK_EQUAL((Space::read(last.get()) - Space::read(start.get())).norm(), 0.);
    BOOST_CHECK(
        !space->validatePath({start.get(), goal.get()}, [si](const ob::State *state) { return si->isValid(state); }));
    Space::Vector invalid = Space::read(goal.get());
    invalid[0] = std::numeric_limits<double>::infinity();
    Space::write(invalid, goal.get());
    BOOST_CHECK(!space->steer(start.get(), goal.get()));
}

BOOST_AUTO_TEST_CASE(ApproximateNodesNeverResetTheCarriedResidual)
{
    using NonlinearSpace = ob::ResidualStateSpace<NonlinearResidualModel>;
    using NonlinearSolver = residual::Steering<NonlinearResidualModel>;
    auto options = settings();
    options.verifyGrid = false;
    options.minimumEffort = false;
    options.endpointTolerance = 1e-4;
    NonlinearSolver solver({}, 1., options);
    NonlinearSolver::Eta a = NonlinearSolver::Eta::Zero(), b = a, c = a;
    b[0] = .1;
    c[0] = .2;
    const auto source = NonlinearSolver::Residual::Zero().eval();
    const auto actual =
        solver.rollout(solver.curve(a, b, NonlinearSolver::Coeff::Zero()), source, options.steps).back();
    auto nominal = actual;
    nominal[0] += 2e-5;
    const auto goal = solver.rollout(solver.curve(b, c, NonlinearSolver::Coeff::Zero()), nominal, options.steps).back();
    auto space = std::make_shared<NonlinearSpace>(NonlinearResidualModel{}, std::vector<double>{1.}, options);
    ob::RealVectorBounds bounds(NonlinearSpace::DIMENSION);
    bounds.setLow(-2.);
    bounds.setHigh(2.);
    space->setBounds(bounds);
    ob::ScopedState<> first(space), middle(space), last(space);
    NonlinearSpace::write(NonlinearSpace::pack(a, source), first.get());
    NonlinearSpace::write(NonlinearSpace::pack(b, nominal), middle.get());
    NonlinearSpace::write(NonlinearSpace::pack(c, goal), last.get());
    const auto path = space->validatePath({first.get(), middle.get(), last.get()});
    BOOST_REQUIRE(path);
    BOOST_REQUIRE_EQUAL(path->size(), 2u);
    BOOST_CHECK_EQUAL(((*path)[1].source - (*path)[0].residual.back()).norm(), 0.);
    BOOST_CHECK_GT(((*path)[1].source - nominal).norm(), 1e-5);
    BOOST_CHECK_SMALL(((*path)[1].residual.back() - goal).norm(), 2 * options.endpointTolerance);
}
