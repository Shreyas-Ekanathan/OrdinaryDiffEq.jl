using OrdinaryDiffEq, Test
using OrdinaryDiffEqLowOrderRK
using OrdinaryDiffEqLowStorageRK: CarpenterKennedy2N54
using OrdinaryDiffEqNonlinearSolve: BrownFullBasicInit

f_ec(u, p, t) = exp(u)
u0 = 0.0 # explosion time is 1.0
tspan = (0.0, 10.0)
prob = ODEProblem(f_ec, u0, tspan)
options = [:reltol => 1.0e-8, :abstol => 1.0e-8]
desired_codes = (ReturnCode.MaxIters, ReturnCode.Unstable)

# Test that sol.retcode is set to the correct value by various ways to
# invoke integrator.

sol = solve(prob, Tsit5(); options...)
@test sol.retcode in desired_codes

integrator = init(prob, Tsit5(); options...)
solve!(integrator)
@test integrator.sol.retcode in desired_codes

integrator = init(prob, Tsit5(); options...)
for _ in integrator
end
@test integrator.sol.retcode in desired_codes

integrator = init(prob, Tsit5(); options...)
step!(integrator, 10.0)
@test integrator.sol.retcode in desired_codes

# Test check_error
integrator = init(prob, Tsit5(); options...)
step!(integrator)
@test check_error(integrator) == ReturnCode.Success
ok = false
for i in 1:(integrator.opts.maxiters)
    step!(integrator)
    if check_error(integrator) in desired_codes
        global ok = true
        # @show i
        break
    end
end
@test ok

let
    function f!(out, u, _, t)
        return out[1] = u[1] + 1 - sin(t)
    end
    mprob = ODEProblem(ODEFunction(f!, mass_matrix = [0.0;;]), [0.0], (0, 2.0))
    @test solve(mprob, Rosenbrock23(); initializealg = BrownFullBasicInit()).retcode == ReturnCode.Success
end

@testset "Callbacks shouldn't disable error checking" begin
    callback = ContinuousCallback((u, t, integ) -> t - prevfloat(0.5), Returns(nothing))
    prob = ODEProblem((u, p, t) -> u, 0.0, (0.0, 1); tstops = [0.5], callback)
    sol = solve(prob, FBDF(), maxiters = 30)
    @test sol.stats.naccept + sol.stats.nreject <= 30
    @test_broken sol.retcode = ReturnCode.Success
end

@test_throws ArgumentError solve(prob, Euler(), dt = 0.1, adaptive = true)
@test_throws ArgumentError solve(prob, Euler())

@testset "Failed domain checks reject a step" begin
    function constant_rate!(du, u, p, t)
        du[1] = 1.0
        return nothing
    end
    problems = (
        ODEProblem((u, p, t) -> 1.0, 1.0, (0.0, 0.1)),
        ODEProblem(constant_rate!, [1.0], (0.0, 0.1)),
    )
    checks = ((u, p, t) -> iszero(t),)
    for prob in problems, options in ((; adaptive = false), (; force_dtmin = true, dtmin = 0.1))
        @testset "$(typeof(prob.u0)), $(options)" begin
            sol = solve(prob, Tsit5(); dt = 0.1, domain_checks = checks, options...)
            @test sol.retcode == ReturnCode.Unstable
            @test sol.t == [0.0]
            @test sol.u == [prob.u0]
            @test sol.stats.naccept == 0
            @test sol.stats.nreject >= 1

            integrator = init(
                prob, Tsit5(); dt = 0.1, domain_checks = checks, save_start = false, options...
            )
            @test step!(integrator) == ReturnCode.Unstable
            @test integrator.t == 0.0
            @test integrator.sol.u == [prob.u0]
        end
    end

    prob = first(problems)
    checks = ((u, p, t) -> !iszero(t),)
    sol = solve(prob, Tsit5(); dt = 0.1, dtmin = 0.01, force_dtmin = true, domain_checks = checks)
    @test sol.retcode == ReturnCode.Unstable
    @test sol.t == [0.0]
    @test sol.u == [1.0]

    prob = ODEProblem((u, p, t) -> -10u, 1.0, (0.0, 0.2))
    checks = ((u, p, t) -> u > 0,)
    sol = solve(prob, Tsit5(); dt = 0.2, domain_checks = checks)
    @test sol.retcode == ReturnCode.Success
    @test sol.stats.nreject > 0
    @test sol.u[end] ≈ exp(-2) rtol = 1.0e-3
end

@testset "Rollback without a solver-owned previous state" begin
    prob = ODEProblem((du, u, p, t) -> fill!(du, 1.0), [1.0], (0.0, 0.1))
    checks = ((u, p, t) -> iszero(t),)
    integrator = init(
        prob, CarpenterKennedy2N54(); adaptive = false, dt = 0.1,
        domain_checks = checks, dense = false, calck = false, save_start = false
    )
    @test step!(integrator) == ReturnCode.Unstable
    @test integrator.u == [1.0]
    @test integrator.sol.u == [[1.0]]
end

@testset "Integrators sharing a concretized problem have independent guards" begin
    prob = ODEProblem((u, p, t) -> 1.0, 1.0, (0.0, 0.1))
    allow = Ref(true)
    checks = ((u, p, t) -> allow[],)
    rejecting = init(prob, Tsit5(); adaptive = false, dt = 0.1, domain_checks = checks)
    other = init(rejecting.sol.prob, Tsit5(); adaptive = false, dt = 0.1)
    allow[] = false
    @test isnan(rejecting.f(1.0, rejecting.p, 0.1))
    allow[] = true
    @test solve!(other).retcode == ReturnCode.Success
    @test other.u ≈ 1.1
    @test step!(rejecting) == ReturnCode.Unstable
    @test rejecting.t == 0.0

    allow[] = false
    @test isnan(rejecting.f(1.0, rejecting.p, 0.1))
    allow[] = true
    reinit!(rejecting)
    @test solve!(rejecting).retcode == ReturnCode.Success
end
