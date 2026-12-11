using Quantica: GreenFunction, GreenSlice, GreenSolution, zerocell, CellOrbitals, ncontacts,
    solver, Diagonal, blockeltype

using ArnoldiMethod  # for KPM bandrange
using LinearAlgebra

@testset "basic greenfunctions" begin
    h0 = LP.honeycomb() |> hamiltonian(hopping(SA[0 1; 1 0]), orbitals = 2) |> supercell(region = RP.circle(5))  # small: h0´ + Spectrum re-diagonalizes on every call
    h0´ = h0 |> @hopping!((t; p = 1) -> p*t)
    s0 = GS.SparseLU()
    s0´ = GS.Spectrum()
    h1 = LP.square() |> hamiltonian(@onsite((; o = 1) -> o*I) + hopping(SA[0 1; 1 0]), orbitals = 2) |> supercell((1,0), region = r -> abs(r[2]) < 2)
    s1 = GS.Schur()
    s1´ = GS.Schur(boundary = -1)
    for (h, s) in zip((h0, h0, h0´, h1, h1), (s0, s0´, s0´, s1, s1´))
        testgreen(h, s; o = 2, allpairs = true)
    end
    # This ensures that flat_sync! is called with multiorbitals when call!-ing ph upon calling g
    g = LP.square() |> hamiltonian(@onsite(()->I), orbitals = 2) |> supercell |> greenfunction
    @test g[](0.0 + 0im) ≈ SA[-1 0; 0 -1]
    g = LP.linear() |> hopping(0) + @onsite((;ω=0) -> ω)|> greenfunction;
    @test only(g[sites(SA[1],1)](1.0; ω = 0)) ≈ 1.0   atol = 0.000001
    @test only(g[sites(SA[1],1)](1.0; ω = -1)) ≈ 0.5  atol = 0.000001
    gs = g[sites(SA[1],1)]
    @test gs(0.2) !== gs(0.3)
    @test Quantica.call!(gs, 0.2) === Quantica.call!(gs, 0.2)
    gs = g[cells = SA[2]]
    @test Quantica.call!(gs, 0.2) === Quantica.call!(gs, 0.2)
end

@testset "GreenFunction partial evaluation" begin
    g = LP.linear() |> hamiltonian(@hopping((; q = 1) -> q*I), orbitals = 2) |> attach(@onsite((ω; p = 0) ->p*SA[0 1; 1 0]), cells = 1) |> greenfunction
    g´ = g(p = 2)
    h´, h = hamiltonian(g´), hamiltonian(g)
    @test h´ !== h
    @test h´ == h(p = 2)
    @test g(0.2, p = 2)[] == g´(0.2)[]
    @test g(0.2, p = 1)[] != g´(0.2, p = 1)[]       # p = 1 is ignored by g´, fixed to p = 2
    @test solver(g) !== solver(parent(solver(g´)))  # no aliasing
    gs = g[]
    gs´ = gs(p = 2)
    @test gs´ isa GreenSlice
    @test gs´(0.3) == gs(0.3, p = 2)
    @test gs´(0.3, p = 1) != gs(0.3, p = 1)
end

@testset "GreenSolvers applicability" begin
    h = HP.graphene()
    @test_throws ArgumentError greenfunction(h, GS.KPM())
    @test_throws ArgumentError greenfunction(h, GS.SparseLU())
    @test_throws ArgumentError greenfunction(h, GS.Spectrum())
    h = supercell(h)
    @test_throws ArgumentError greenfunction(h, GS.Schur())
    @test_throws ArgumentError greenfunction(h, GS.Bands())
    h = LP.honeycomb() |> @onsite((; o = 1) -> o*I) |> supercell
    @test greenfunction(h, GS.Spectrum()) isa GreenFunction
    @test greenfunction(h(), GS.Spectrum()) isa GreenFunction
    # GS.Spectrum requires a Hermitian h (Lehmann representation)
    @test_throws ArgumentError greenfunction(h(o = im), GS.Spectrum())
    g = greenfunction(h, GS.Spectrum())
    @test g(0.2; o = 2)[] isa AbstractMatrix
    @test_throws ArgumentError g(0.2; o = im)
    @test_throws ArgumentError g(; o = im)
end

@testset "greenfunction KPM" begin
    g = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1)) |> supercell(region = RP.circle(20)) |>
        attach(nothing, region = RP.circle(1)) |> greenfunction(GS.KPM(order = 300, bandrange = (-3.1, 3.1)))
    ρs = ldos(g[1], kernel = missing)
    for ω in -3:0.1:3
        @test all(>=(0), ρs(ω))
    end

    ω = -0.1
    gωs = g[1](ω)
    ρflat = -imag.(diag(gωs))/pi
    @test all(>(0), ρflat)
    ρs = ldos(g[1], kernel = missing)
    ρ = ρs(ω)
    @test sum(ρ) ≈ sum(ρflat)
    @test (length(ρflat), length(ρ)) == (9, 9)

    ω = -0.1
    gωs = g[1](ω)
    ρflat = -imag.(diag(gωs))/pi
    @test all(>(0), ρflat)
    ρs = ldos(g[1], kernel = I)
    ρ = ρs(ω)
    @test ρ isa OrbitalSliceVector
    @test sum(ρ) ≈ sum(ρflat)
    @test (length(ρflat), length(ρ)) == (9, 6)

    g = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1)) |> supercell(region = RP.circle(20)) |>
        attach(nothing, region = RP.circle(1)) |> greenfunction(GS.KPM(order = 500))
    gωs = g[1](ω)
    ρflat´ = -imag.(diag(gωs))/pi
    ρ´ = ldos(g[1], kernel = I)(ω)
    @test all(<(0.01), abs.(ρ .- ρ´))
    @test all(<(0.01), abs.(ρflat .- ρflat´))
    @test_throws ArgumentError g[sites((), 3:4)](ω)
    @test g[:](ω) == g[1](ω) == g(ω)[1] == g(ω)[:]

    g´ = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1)) |> supercell(region = RP.circle(20)) |>
        attach(g[1], hopping((r, dr) -> I, range = 1), region = RP.circle(1)) |> attach(nothing, region = RP.circle(1, (2,2))) |>
        greenfunction(GS.KPM(order = 500))
    ρs = ldos(g´[1])
    for ω in -3:0.1:3
        @test all(>=(0), ρs(ω))
    end

    h = HP.graphene(a0 = 1) |> supercell(region = RP.circle(20))
    hmat = h[()]
    g = h |> attach(nothing, region = RP.circle(1)) |> greenfunction(GS.KPM(order = 500, kernel = hmat))
    ρs = ldos(g[1])
    for ω in subdiv(-3, 3, 20)
        @test all(x -> sign(x) == sign(ω), ρs(ω))
    end

    # Issue 413
    @test Quantica.jackson!(ones(201))[1] == 1
    h = LP.honeycomb() |> hopping(1) |> supercell(region = RP.circle(10))
    g = h |> attach(nothing, region = RP.circle(0.6)) |>
        greenfunction(GS.KPM(order = 200, bandrange = (-3.1, 3.1)))
    @test densitymatrix(g[diagonal(1)])(0.0) ≈ 0.5*I
end

@testset "greenfunction bands" begin
    h = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1))
    ga = h |> attach(nothing, cells = 1) |> greenfunction()
    gb = h |> attach(nothing, cells = 1) |> greenfunction(GS.Bands(boundary = 2 => -3))
    for g in (ga, gb)
        @test Quantica.solver(g) isa Quantica.AppliedBandsGreenSolver
        @test bands(g) isa Quantica.Subband
        g1 = g[1](0.2)
        @test size(g1) == (3,3)
        @test abs(g1[2,2] - 1/0.2) < 0.02
        @test all(x -> Quantica.chopsmall(imag(x)) ≈ 0, g1[2,:])
        @test all(x -> Quantica.chopsmall(imag(x)) ≈ 0, g1[:,2])
        g2 = g[sites((0,0),:), sites((1,1),2)](0.2)
        @test size(g2) == (3,1)
    end

    ha = LP.honeycomb() |> hopping(1) |> supercell((1,-1), region = r -> abs(r[2])<2)
    hb = LP.honeycomb() |> hopping(1, range = 1) |> supercell((1,-1), region = r -> abs(r[2])<2)
    hc = LP.honeycomb() |> hamiltonian(hopping(I, range = 1), orbitals = (2,1)) |> supercell((3,-3), region = r -> abs(r[2])<2)
    hd = LP.square() |> hopping(1) |> supercell((1,0), region = r -> abs(r[2])<2)
    for h in (ha, hb, hc, hd)
        gc = h |> attach(nothing, cells = 3) |> greenfunction(GS.Bands(subdiv(-π, π, 89)))
        gd = h |> attach(nothing, cells = 3) |> greenfunction(GS.Schur())
        @test maximum(abs.(gc[cells = 1](0.5) - gd[cells = 1](0.5))) < 0.08
        @test all(>=(0), ldos(gc[1])(0.2))
        @test all(>=(0), ldos(gc[region = RP.circle(2)])(0.2))

        gc = h |> attach(nothing, cells = 3) |> greenfunction(GS.Bands(subdiv(-π, π, 89), boundary = 1 => 0))
        gd = h |> attach(nothing, cells = 3) |> greenfunction(GS.Schur(boundary = 0))
        @test maximum(abs.(gc[cells = 1](0.5) - gd[cells = 1](0.5))) < 0.08
        @test all(>=(0), ldos(gc[1])(0.2))
        @test all(>=(0), ldos(gc[region = RP.circle(2)])(0.2))
    end

    # Issue #252
    g = LP.honeycomb() |> hopping(1, range = 3) |> supercell((1,-1), (1,1)) |>
        attach(nothing, region = RP.circle(1, SA[2,3])) |> attach(nothing, region = RP.circle(1, SA[3,-3])) |>
        greenfunction(GS.Bands(subdiv(-π, π, 13), subdiv(-π, π, 13), boundary = 2=>-3))
    @test g isa GreenFunction
    @test iszero(g[cells = SA[1,-3]](0.2))

    # Issue #257
    h = LP.square() |> hopping(-1)
    ϕs = subdiv(0, 0.6π, 2)
    b = bands(h, ϕs, ϕs, showprogress = false)
    g = h |> attach(@onsite(ω->-im), cells = SA[20,0]) |> greenfunction(GS.Bands(ϕs, ϕs))
    @test g(-1)[sites(SA[1,-1], 1), sites(1)] isa AbstractMatrix

    # exercise band digagonal fastpath
    g = h |> greenfunction(GS.Bands(ϕs, ϕs))
    @test g(-0.2)[diagonal(sites(SA[1,2], :))] isa AbstractMatrix
end

@testset "greenfunction 32bit" begin
    # GS.Bands
    # skip for older versions due to https://github.com/JuliaLang/julia/issues/53054
    # which makes solve not deterministic when adding sufficiently many band simplices
    if VERSION >= v"1.11.0-DEV.632"
        h = HP.graphene(type = Float32)
        s = GS.Bands()
        testgreen(h, s)
    end
    h = HP.graphene(type = Float32, a0 = 1) |> supercell(10) |> supercell
    s = GS.SparseLU()
    testgreen(h, s)

    # GS.Schur
    h = HP.graphene(type = Float32, a0 = 1) |> supercell((1,-1), region = r -> 0<=r[2]<=3)
    s = GS.Schur()
    testgreen(h, s)
    s = GS.Schur(boundary = -1)
    testgreen(h, s)

    # GS.KPM
    g = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1), type = Float32) |>
        supercell(region = RP.circle(20)) |>
        attach(nothing, region = RP.circle(1)) |> greenfunction(GS.KPM(order = 300, bandrange = (-3.1, 3.1)))
    ρs = ldos(g[1], kernel = missing)
    @test all(ω -> sum(ρs(ω))>=0, -3:0.1:3)
end

@testset "greenfunction sparse slicing" begin
    g = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1)) |> supercell((2,-2), region = r -> 0<=r[2]<=5) |>
        attach(nothing, cells = 2, region = r -> 0<=r[2]<=2) |> attach(nothing, cells = 3) |>
        greenfunction(GS.Schur(boundary = -2))
    ω = 0.6
    @test g[diagonal(2)](ω) isa OrbitalSliceMatrix
    @test g[diagonal(2)](ω) == g(ω)[diagonal(2)]
    @test g[diagonal(:)](ω) == g(ω)[diagonal(:)]
    @test size(g[diagonal(1)](ω)) == (12,12)
    @test size(g[diagonal(1, kernel = I)](ω)) == (8,8)
    @test size(g[diagonal(:)](ω),1) == size(g[diagonal(1)](ω),1) + size(g[diagonal(2)](ω),1) == 48
    @test size(g[diagonal(:, kernel = I)](ω),1) == size(g[diagonal(1, kernel = I)](ω),1) + size(g[diagonal(2, kernel = I)](ω),1) == 32
    @test size(g[diagonal(cells = 2:3)](ω)) == (72, 72)
    @test size(g[diagonal(cells = 2:3, kernel = I)](ω)) == (48, 48)
    @test ldos(g[1], kernel = I)(ω) ≈ -imag.(diag(g[diagonal(1; kernel = I)](ω))) ./ π
    gs = g[diagonal(cells = 2:3)]
    @test Quantica.call!(gs, ω) === Quantica.call!(gs, 2ω)
    inds = (1, :, (; cells = 1, sublats = :B), sites(2, 1:3), sites(0, 2), sites(3, :))
    for i in inds
        @test g(0.2)[diagonal(i)] isa Union{OrbitalSliceMatrix, AbstractMatrix}
    end
    gg = g(ω)[sitepairs(range = 1/sqrt(3))]
    @test gg isa OrbitalSliceMatrix{ComplexF64,Quantica.SparseMatrixCSC{ComplexF64, Int64}}
    @test size(gg) == Quantica.flatsize(g) .* (3, 1)
    @test_throws DimensionMismatch g(ω)[sitepairs(range = 1, sublats = :B => :B, kernel = SA[1 0; 0 -1])]
    gg = g(ω)[sitepairs(range = 1, sublats = :A => :A, kernel = I)]
    @test size(gg) == size(g, 1) .* (3, 1)

    g = HP.graphene(a0 = 1, t0 = 1, orbitals = (2,1)) |> supercell((1, -1)) |>
           greenfunction(GS.Schur(boundary = -2))
    ω = 0.6
    gg = g(ω)[sitepairs(range = 1)]
    gg´ = g(ω)[orbaxes(gg)...]
    @test gg .* gg´ ≈ gg .* gg
end

@testset "OrbitalSliceArray slicing" begin
    g = LP.linear() |> hopping(1) + onsite(1) |> supercell(4) |> greenfunction
    gmat = g[cells = SA[2]](0.2)
    @test gmat isa Quantica.OrbitalSliceMatrix
    @test size(gmat) == (4, 4)
    gmat´ = gmat[cells = SA[1]]
    @test gmat´ isa Quantica.OrbitalSliceMatrix
    @test isempty(gmat´)
    gmat = g[(; cells = SA[2]), sites(SA[1], 1:2)](0.2)
    @test gmat isa Matrix
    @test size(gmat) == (4, 2)
    gmat = g[(; cells = SA[1]), (; region = r -> 3<=r[1]<=5)](0.2)
    @test gmat isa Quantica.OrbitalSliceMatrix
    @test size(gmat) == (4, 3)
    gmat´ = gmat[(; cells = SA[1]), (; cells = SA[0])]
    @test gmat´ isa Quantica.OrbitalSliceMatrix
    @test size(gmat´) == (4, 1)
    gmat´ = gmat[(; cells = SA[1])]
    @test gmat´ isa Quantica.OrbitalSliceMatrix
    @test size(gmat´) == (4, 2)
    @test_throws Quantica.Dictionaries.IndexError gmat[sites(SA[1],:)]  # `:` means all sites in cell
    gmat´ = gmat[sites(SA[1], 1:2)]
    @test gmat´ isa Matrix
    @test size(gmat´) == (2, 2)
    c = sites(SA[1], 1)
    @test allocs(view, gmat, c) <= 2
    i, j = orbaxes(gmat)
    @test g(0.2)[i, j] isa Quantica.OrbitalSliceMatrix
    @test gmat[c] isa Matrix
end

@testset "SparseLU symbolic reuse across energies" begin
    h = LP.linear() |> hopping(1) |> supercell(4) |> supercell
    g = greenfunction(h, GS.SparseLU())
    ω1, ω2 = 0.2 + 0.1im, 0.8 + 0.1im
    g1, g2 = g(ω1), g(ω2)

    F1 = Quantica.slicer(g1).fact
    F2 = Quantica.slicer(g2).fact
    @test F1.symbolic === F2.symbolic
    @test F1.numeric !== F2.numeric
    @test F1.nzval !== F2.nzval

    # Read both blocks after the second solve to catch overwriting of the first.
    H = Matrix(h[()])
    left, right = sites((), 1:2), sites((), 3:4)
    for (gω, ω) in ((g1, ω1), (g2, ω2))
        G = inv(ω * I - H)
        @test gω[right, left] ≈ G[3:4, 1:2]
    end
end

function rgf_test_partition(groups, adjacency, component)
    @test all(!isempty, groups)
    @test sort(vcat(groups...)) == sort(component)
    levels = zeros(Int, length(adjacency))
    for (level, group) in enumerate(groups), site in group
        levels[site] = level
    end
    @test all(abs(levels[i] - levels[j]) <= 1 for i in component for j in adjacency[i])
    return levels
end

function rgf_test_layout(g)
    applied = solver(g)
    invgreen = Quantica.inverse_green(applied)
    A = Quantica.matrix(invgreen)
    groups = Quantica.rgf_groups(applied)
    @test all(!isempty, groups)
    @test sort(vcat(groups...)) == collect(axes(A, 1))
    levels = zeros(Int, size(A, 1))
    for (level, group) in enumerate(groups), orbital in group
        levels[orbital] = level
    end
    rows = Quantica.rowvals(A)
    @test all(
        abs(levels[rows[ptr]] - levels[col]) <= 1
        for col in axes(A, 2) for ptr in Quantica.nzrange(A, col)
    )
    return groups
end

function rgf_test_finalized_candidates(g, h, components, footprints)
    adjacency = Quantica.rgf_site_adjacency(h[unflat()])
    bs = Quantica.blockstructure(h)
    weights = [length(Quantica.flatrange(bs, i)) for i in 1:Quantica.unflatsize(bs)]
    twoseed, allone =
        Quantica.rgf_contact_slices(adjacency, components, footprints, weights)
    candidates = (twoseed, allone)
    invgreen = Quantica.inverse_green(solver(g))
    layouts = map(candidates) do candidate
        isnothing(candidate) && return nothing
        orbitals = [
            [j for i in group for j in Quantica.flatrange(bs, i)] for group in candidate
        ]
        Quantica.rgf_initial_layout(invgreen, orbitals, Quantica.flatsize(h))
    end
    return layouts
end

rgf_test_score(layout) = sum(length(group)^3 for group in Quantica.rgf_groups(layout))

@testset "RGF Wimmer-Richter partitioning" begin
    chain = [
        [2],
        [1, 3],
        [2, 4],
        [3, 5],
        [4, 6],
        [5, 7],
        [6],
    ]
    component = collect(1:7)
    groups = Quantica.rgf_bisect(chain, component, [1], [7], ones(Int, 7))
    @test groups == [[i] for i in component]
    @test rgf_test_partition(groups, chain, component) == component
    @test Quantica.rgf_bisect(chain, component, [1], [7], ones(Int, 7)) == groups

    # Sites 2 and 4 are forced into the same half. Their combined orbital weight exceeds
    # the ideal target, but the four-level partition must remain structurally valid.
    forced = [[2, 4], [1, 3, 4], [2, 4, 5], [1, 2, 3], [3]]
    weights = [1, 1, 1, 4, 1]
    groups = Quantica.rgf_bisect(forced, collect(1:5), [1], [5], weights)
    @test groups == [[1], [2, 4], [3], [5]]
    @test [sum(weights[i] for i in group) for group in groups] == [1, 5, 1, 1]
    rgf_test_partition(groups, forced, collect(1:5))

    # The first recursive half targets one of three interior levels. Site 6 has two
    # orbitals, so it balances the first interior level exactly with site 2.
    weighted = [
        [2],
        [1, 3],
        [2, 4, 6, 7],
        [3, 5],
        [4],
        [3],
        [3],
    ]
    weights = [1, 1, 1, 1, 1, 2, 4]
    groups = Quantica.rgf_bisect(weighted, collect(1:7), [1], [5], weights)
    @test sum(weights[i] for i in groups[2]) == 3
    @test 6 in groups[2]
    @test 7 in groups[3]
    rgf_test_partition(groups, weighted, collect(1:7))

    adjacent = [[2, 3], [1, 4], [1], [2]]
    groups = Quantica.rgf_bisect(adjacent, collect(1:4), [1], [2], ones(Int, 4))
    @test groups == [[1, 3], [2, 4]]
    rgf_test_partition(groups, adjacent, collect(1:4))

    twoseed, allone = Quantica.rgf_contact_slices(
        chain, [component], [[1, 2], [2, 3], [7]], ones(Int, 7)
    )
    @test isnothing(allone)
    @test Set(first(twoseed)) == Set((1, 2, 3))
    @test last(twoseed) == [7]
    rgf_test_partition(twoseed, chain, component)

    twoseed, allone = Quantica.rgf_contact_slices(
        chain, [component], [[1], [4], [7]], ones(Int, 7)
    )
    @test !isnothing(allone)
    rgf_test_partition(twoseed, chain, component)
    rgf_test_partition(allone, chain, component)

    covered, alternate = Quantica.rgf_contact_slices(
        chain, [component], [component], ones(Int, 7)
    )
    @test covered == [component]
    @test isnothing(alternate)
end

@testset "RGF finite devices and slice layouts" begin
    hsingle = LP.linear() |>
        hamiltonian(onsite(SA[0.2 0.1im; -0.1im -0.3]), orbitals = 2) |>
        supercell
    ωsingle = 0.4 + 0.2im
    expected = inv(ωsingle * I - Matrix(hsingle[()]))
    @test Matrix(greenfunction(hsingle, GS.RGF())(ωsingle)[]) ≈ expected
    @test Matrix(greenfunction(hsingle, GS.RGF(slices = [[1]]))(ωsingle)[]) ≈
        expected

    hperiodic = LP.linear() |> hopping(1)
    @test_throws ArgumentError greenfunction(hperiodic, GS.RGF())

    lat = lattice(
        sublat(2, name = :C),
        sublat(0, name = :A),
        sublat(1, name = :B),
        sublat(5, name = :D),
    )
    hab = SA[1+im 0; 0 0.5-im; 0.2im 0.1]
    hbc = SA[0.4+0.2im -0.3im 0.1]
    model = onsite(0.1I) +
        plusadjoint(hopping(hab, sublats = :A => :B, range = (0.9, 1.1))) +
        plusadjoint(hopping(hbc, sublats = :B => :C, range = (0.9, 1.1)))
    h = hamiltonian(lat, model, orbitals = (1, 2, 3, 2))
    groups = [[2], [3], [1], [4]]
    gauto = greenfunction(h, GS.RGF())
    ggrouped = greenfunction(h, GS.RGF(slices = groups))
    glu = greenfunction(h, GS.SparseLU())
    ω = 0.4 + 0.3im
    gautoω, ggroupedω, gluω = gauto(ω), ggrouped(ω), glu(ω)
    allsites = sites((), 1:4)
    expected = inv(ω * I - Matrix(h[()]))
    @test Matrix(gautoω[allsites, allsites]) ≈ expected
    @test Matrix(ggroupedω[allsites, allsites]) ≈ expected
    @test Matrix(ggroupedω[allsites, allsites]) ≈ Matrix(gluω[allsites, allsites])

    slices = map(group -> sites((), group), groups)
    for row in slices, col in slices
        @test ggroupedω[row, col] ≈ gluω[row, col]
    end
    noncontiguous = sites((), (4, 2))
    @test ggroupedω[noncontiguous, noncontiguous] ≈
        gluω[noncontiguous, noncontiguous]
    @test iszero(ggroupedω[sites((), 4), sites((), 1:3)])

    badgroups = (
        [[1], [2, 3]],
        [[1, 2], Int[], [3, 4]],
        [[1], [2], [3], [4, 5]],
        [[1], [2, 3], [3, 4]],
    )
    for bad in badgroups
        @test_throws ArgumentError greenfunction(h, GS.RGF(slices = bad))
    end
end

@testset "RGF automatic contact selection" begin
    h = LP.linear() |> onsite(0.2) - hopping(0.7) |> supercell(5) |> supercell

    bare = greenfunction(h, GS.RGF())
    @test rgf_test_layout(bare) == [[1], [2], [3], [4], [5]]

    ohmarker = h |> attach(nothing, region = r -> r[1] == 2)
    gmarker = greenfunction(ohmarker, GS.RGF())
    @test ncontacts(gmarker) == 1
    @test rgf_test_layout(gmarker) == [[3], [2, 4], [1, 5]]

    physical = @onsite(ω -> -0.25im)
    oh = ohmarker |> attach(physical, region = r -> r[1] == 0)
    grgf = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())
    @test ncontacts(grgf) == 2
    @test rgf_test_layout(grgf) == [[1], [2], [3], [4], [5]]
    ω = 0.35 + 0.15im
    for i in 1:2, j in 1:2
        @test grgf(ω)[i, j] ≈ glu(ω)[i, j]
    end

    explicit = [[1, 2], [3], [4, 5]]
    gexplicit = greenfunction(oh, GS.RGF(slices = explicit))
    @test rgf_test_layout(gexplicit) == explicit

    ohcovered = h |> attach(physical, region = Returns(true))
    gcovered = greenfunction(ohcovered, GS.RGF())
    @test rgf_test_layout(gcovered) == [collect(1:5)]
end

@testset "RGF angled and overlapping contacts" begin
    h = LP.square() |> onsite(0.2) - hopping(0.7) |>
        supercell(3, 3) |> supercell
    left = @onsite(ω -> 0.05 - 0.2im)
    top = @onsite(ω -> -0.03 - 0.15im)
    oh = h |>
        attach(left, region = r -> r[1] == 0 && r[2] < 2) |>
        attach(top, region = r -> r[2] == 2 && r[1] > 0)
    grgf = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())
    groups = rgf_test_layout(grgf)
    @test first(groups) == [1, 2]
    @test last(groups) == [6, 9]
    @test rgf_test_layout(greenfunction(oh, GS.RGF())) == groups

    ω = 0.4 + 0.2im
    grgfω, gluω = grgf(ω), glu(ω)
    for i in 1:2, j in 1:2
        @test size(grgfω[i, j]) == (2, 2)
        @test grgfω[i, j] ≈ gluω[i, j]
    end

    ohoverlap = h |>
        attach(left, region = r -> r[1] == 0) |>
        attach(top, region = r -> r[2] == 2)
    goverlap = greenfunction(ohoverlap, GS.RGF())
    gluoverlap = greenfunction(ohoverlap, GS.SparseLU())
    groups = rgf_test_layout(goverlap)
    @test Set(first(groups)) == Set((1, 2, 3, 6, 9))
    goverlapω, gluoverlapω = goverlap(ω), gluoverlap(ω)
    for i in 1:2, j in 1:2
        @test size(goverlapω[i, j]) == (3, 3)
        @test goverlapω[i, j] ≈ gluoverlapω[i, j]
    end
end

@testset "RGF finalized multiterminal candidates" begin
    h = LP.square() |> onsite(0.2) - hopping(0.7) |>
        supercell(3, 3) |> supercell
    contact = @onsite(ω -> -0.2im)
    oh = h |>
        attach(contact, region = r -> r == SA[0, 1]) |>
        attach(contact, region = r -> r == SA[2, 1]) |>
        attach(contact, region = r -> r == SA[1, 0]) |>
        attach(contact, region = r -> r == SA[1, 2])
    grgf = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())
    components = [collect(1:9)]
    footprints = [[2], [8], [4], [6]]
    twoseed, allone = rgf_test_finalized_candidates(grgf, h, components, footprints)
    @test rgf_test_score(twoseed) < rgf_test_score(allone)
    @test rgf_test_layout(grgf) == Quantica.rgf_groups(twoseed)

    ω = 0.45 + 0.2im
    grgfω, gluω = grgf(ω), glu(ω)
    for i in 1:4, j in 1:4
        @test size(grgfω[i, j]) == (1, 1)
        @test grgfω[i, j] ≈ gluω[i, j]
    end

    lat = lattice(
        sublat(SA[0, 0], name = :s1),
        sublat(SA[0, 1], name = :s2),
        sublat(SA[0, 2], name = :s3),
        sublat(SA[1, 0], name = :s4),
        sublat(SA[1, 1], name = :s5),
        sublat(SA[1, 2], name = :s6),
        sublat(SA[2, 0], name = :s7),
        sublat(SA[2, 1], name = :s8),
        sublat(SA[2, 2], name = :s9),
    )
    weights = (1, 1, 1, 1, 1, 3, 1, 1, 5)
    hweighted = hamiltonian(
        lat, onsite(0.2I) - hopping(0.7I, range = (0.9, 1.1)), orbitals = weights
    )
    ohweighted = hweighted |>
        attach(contact, region = r -> r == SA[0, 1]) |>
        attach(contact, region = r -> r == SA[2, 1]) |>
        attach(contact, region = r -> r == SA[1, 0]) |>
        attach(contact, region = r -> r == SA[1, 2])
    gweighted = greenfunction(ohweighted, GS.RGF())
    twoseed, allone =
        rgf_test_finalized_candidates(gweighted, hweighted, components, footprints)
    @test rgf_test_score(twoseed) == rgf_test_score(allone)
    @test rgf_test_layout(gweighted) == Quantica.rgf_groups(twoseed)
end

@testset "RGF finalized all-one candidate" begin
    lat = lattice(
        (sublat(x, name = Symbol(:s, i)) for (i, x) in
         enumerate((-3, -2, 0, 1, 2, 3, 4, 5, 6)))...
    )
    h = hamiltonian(lat, onsite(0.2) - hopping(0.7, range = (0.9, 1.1)))
    contact = @onsite(ω -> -0.2im)
    glead = LP.linear() |> onsite(0.4) - hopping(1) |>
        greenfunction(GS.Schur(boundary = 0))
    oh = h |>
        attach(contact, region = r -> r[1] == 0) |>
        attach(contact, region = r -> r[1] == 3) |>
        attach(
            glead, hopping(0.6, range = Inf),
            region = r -> r[1] == -3 || r[1] == 6,
        )
    grgf = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())

    components = [[1, 2], collect(3:9)]
    footprints = [[3], [6], [1, 9]]
    adjacency = Quantica.rgf_site_adjacency(h[unflat()])
    sites, sites´ = Quantica.rgf_contact_slices(
        adjacency, components, footprints, ones(Int, 9)
    )
    rawscore(groups) = sum(length(group)^3 for group in groups)
    @test rawscore(sites) < rawscore(sites´)

    twoseed, allone = rgf_test_finalized_candidates(grgf, h, components, footprints)
    @test rgf_test_score(allone) < rgf_test_score(twoseed)
    @test rgf_test_layout(grgf) == Quantica.rgf_groups(allone)
    ω = 0.4 + 0.2im
    @test Matrix(grgf(ω)[:, :]) ≈ Matrix(glu(ω)[:, :])
end

@testset "RGF uncontacted component" begin
    lat = lattice(
        sublat(0, name = :a),
        sublat(1, name = :b),
        sublat(4, name = :c),
        sublat(5, name = :d),
    )
    h = hamiltonian(lat, onsite(0.2) - hopping(0.7, range = (0.9, 1.1)))
    physical = @onsite(ω -> -0.2im)
    oh = h |>
        attach(physical, region = r -> r[1] == 0) |>
        attach(nothing, region = r -> r[1] == 4)
    grgf = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())
    @test rgf_test_layout(grgf) == [[1], [2], [3], [4]]

    ω = 0.4 + 0.2im
    grgfω, gluω = grgf(ω), glu(ω)
    for i in 1:2, j in 1:2
        @test grgfω[i, j] ≈ gluω[i, j]
    end
    @test iszero(grgfω[1, 2])
    @test iszero(grgfω[2, 1])
end

@testset "RGF coherent and directional regular contacts" begin
    h = LP.linear() |> onsite(0.15) - hopping(0.8) |> supercell(5) |> supercell
    spanning = @onsite((ω; γ = 0.2) -> 0.1 - im * γ) +
        @hopping((ω, r, dr; λ = 0) -> λ * (0.3 + 0.2im), range = (1.9, 2.1))
    overlap = @onsite((ω; η = 0.1) -> -0.05 - im * η)
    oh = h |>
        attach(spanning, region = r -> 1 <= r[1] <= 3) |>
        attach(overlap, region = r -> r[1] == 2)
    groups = [[i] for i in 1:5]
    grgf = greenfunction(oh, GS.RGF(slices = groups))
    gauto = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())
    rgf_test_layout(gauto)
    allsites = sites((), 1:5)
    H = Matrix(h[()])

    ω0 = 0.35 + 0.12im
    glu0 = glu(ω0; λ = 0)
    Σ0 = zeros(ComplexF64, 5, 5)
    Σ0[2:4, 2:4] .+= selfenergy(glu0, 1)
    Σ0[3:3, 3:3] .+= selfenergy(glu0, 2)
    expected0 = inv(ω0 * I - H - Σ0)

    ω1 = 0.55 + 0.18im
    glu1 = glu(ω1; λ = 1)
    Σ1 = zeros(ComplexF64, 5, 5)
    Σ1[2:4, 2:4] .+= selfenergy(glu1, 1)
    Σ1[3:3, 3:3] .+= selfenergy(glu1, 2)
    expected1 = inv(ω1 * I - H - Σ1)

    grgf0 = grgf(ω0; λ = 0)
    grgf1 = grgf(ω1; λ = 1)
    gauto0 = gauto(ω0; λ = 0)
    gauto1 = gauto(ω1; λ = 1)
    @test Matrix(grgf1[allsites, allsites]) ≈ expected1
    @test Matrix(gauto0[allsites, allsites]) ≈ expected0
    @test Matrix(gauto1[allsites, allsites]) ≈ expected1
    # Query the first result after the second call to catch aliased reconstruction data.
    @test Matrix(grgf0[allsites, allsites]) ≈ expected0

    for (i, j) in ((1, 2), (2, 1), (4, 5), (5, 4))
        row, col = sites((), i), sites((), j)
        @test grgf1[row, col] ≈ expected1[i:i, j:j]
    end

    hdirectional = LP.linear() |> onsite(0.1) - hopping(0.7) |>
        supercell(4) |> supercell
    σmodel = @hopping((ω, i, j) -->
        ifelse(ind(i) < ind(j), 0.2 + 0.3im, -0.4 + 0.1im), range = 1)
    ohdirectional = hdirectional |>
        attach(σmodel, region = r -> 1 <= r[1] <= 2)
    grgf = greenfunction(ohdirectional, GS.RGF(slices = [[1], [2], [3], [4]]))
    glu = greenfunction(ohdirectional, GS.SparseLU())
    ω = 0.6 + 0.15im
    gluω = glu(ω)
    Σcontact = Matrix(selfenergy(gluω, 1))
    @test Σcontact == ComplexF64[0 0.2 + 0.3im; -0.4 + 0.1im 0]
    Σ = zeros(ComplexF64, 4, 4)
    Σ[2:3, 2:3] .= Σcontact
    expected = inv(ω * I - Matrix(hdirectional[()]) - Σ)
    grgfω = grgf(ω)
    for (i, j) in ((2, 3), (3, 2))
        row, col = sites((), i), sites((), j)
        @test grgfω[row, col] ≈ expected[i:i, j:j]
        @test grgfω[row, col] ≈ gluω[row, col]
    end
end

@testset "RGF extended lead physical projection" begin
    h = LP.linear() |> onsite(0.2) - hopping(0.7) |> supercell(6) |> supercell
    glead = LP.linear() |> onsite(0.4) - hopping(1) |>
        greenfunction(GS.Schur(boundary = 0))
    endpoint(r) = r[1] == 1 || r[1] == 4
    oh = h |> attach(glead, hopping(0.6, range = Inf), region = endpoint)
    groups = [[i] for i in 1:6]
    grgf = greenfunction(oh, GS.RGF(slices = groups))
    gauto = greenfunction(oh, GS.RGF())
    glu = greenfunction(oh, GS.SparseLU())
    rgf_test_layout(gauto)
    ω = 0.3 + 0.2im

    gluω = Quantica.call!(glu, ω)
    invgreen = Quantica.inverse_green(Quantica.solver(parent(gluω)))
    augmented = Matrix(Quantica.matrix(invgreen))
    nphysical = Quantica.flatsize(h)
    expected = inv(augmented)[1:nphysical, 1:nphysical]
    @test size(augmented, 1) > nphysical

    grgfω = grgf(ω)
    allsites = sites((), 1:6)
    @test size(grgfω[]) == (nphysical, nphysical)
    @test Matrix(grgfω[]) ≈ expected
    @test Matrix(gauto(ω)[]) ≈ expected
    @test Matrix(grgfω[allsites, allsites]) ≈ expected

    contactsites = [2, 5]
    @test size(grgfω[1]) == (2, 2)
    @test Matrix(grgfω[1]) ≈ expected[contactsites, contactsites]
    @test Matrix(grgfω[:]) ≈ expected[contactsites, contactsites]
    for (i, j) in ((1, 2), (2, 1), (5, 6), (6, 5))
        row, col = sites((), i), sites((), j)
        @test grgfω[row, col] ≈ expected[i:i, j:j]
    end
end

@testset "RGF singular pivots, copies and precision" begin
    hpivot = LP.linear() |> hopping(1) |> supercell(2) |> supercell
    gpivot = greenfunction(hpivot, GS.RGF(slices = [[1], [2]]))
    ω0 = 0.0 + 0.0im
    @test Matrix(gpivot(ω0)[]) ≈ inv(ω0 * I - Matrix(hpivot[()]))

    hsingular = LP.linear() |> onsite(0) |> supercell
    gsingular = greenfunction(hsingular, GS.RGF())
    @test_throws ArgumentError gsingular(ω0)
    @test_throws "ω = $ω0" gsingular(ω0)
    ωlater = 0.4 + 0.2im
    @test Matrix(gsingular(ωlater)[]) ≈ inv(ωlater * I - Matrix(hsingular[()]))

    for T in (Float32, Float64)
        h = LP.linear(type = T) |> onsite(T(0.2)) - hopping(T(0.7)) |>
            supercell(3) |> supercell
        ω = complex(T(0.3), T(0.1))
        grgfω = greenfunction(h, GS.RGF())(ω)
        gluω = greenfunction(h, GS.SparseLU())(ω)
        @test eltype(grgfω[]) === Complex{T}
        @test grgfω[] ≈ gluω[]
    end

    h = LP.linear() |> @onsite((; μ = 0.1) -> μ) - hopping(0.8) |>
        supercell(4) |> supercell
    g = greenfunction(h, GS.RGF())
    gcopy = Quantica.minimal_callsafe_copy(g)
    ω1, ω2 = 0.2 + 0.1im, 0.7 + 0.2im
    g1 = Quantica.call!(g, ω1; μ = 0.15)
    g2 = Quantica.call!(gcopy, ω2; μ = -0.2)
    expected1 = inv(ω1 * I - Matrix(h(; μ = 0.15)[()]))
    expected2 = inv(ω2 * I - Matrix(h(; μ = -0.2)[()]))
    @test Matrix(g1[]) ≈ expected1
    @test Matrix(g2[]) ≈ expected2
end

@testset "greenfunction aliasing" begin
    # Issue #267
    g = LP.linear() |> hamiltonian(@hopping((; q = 1) -> q*I), orbitals = 2) |> greenfunction
    g´ = Quantica.minimal_callsafe_copy(g)
    @test g(0.2; q = 2)[cells = 1] == g´(0.2; q = 2)[cells = 1]
    @test g´.solver.fsolver.h0 === g´.parent.h.harmonics[1].h
    # The Schur slicer has uninitialized fields whose eventual value depends on the parent hamiltonian
    # at call time, not creation time. This can produce bugs if Quantica.call!(g, ω; params...) is used.
    # The exported g(ω; params...) syntax decouples the slicer's parent Hamiltonian, so it is safe.
    g = LP.linear() |> hamiltonian(@onsite((; q = 1) -> q) + @hopping((; q = 1) -> q)) |> greenfunction
    m = g(0.4, q = 0.1)[cells = 0]
    gs = Quantica.call!(g, 0.4, q = 0.1)
    @test gs[cells = 0] == m
    gs = Quantica.call!(g, 0.4, q = 0.1)
    parent(g)(q = 2)
    @test_broken gs[cells = 0] == m
    # Ensure that g.solver.invgreen alias of parent contacts is not broken by minimal_callsafe_copy
    glead = LP.linear() |> @onsite((; o = 1) -> o) - hopping(1) |> greenfunction(GS.Schur(boundary = 0));
    g = LP.linear() |> -hopping(1) |> supercell |> attach(glead) |> greenfunction;
    g´ = Quantica.minimal_callsafe_copy(g);
    @test g´(0, o = 0)[] == g(0, o = 0)[]
    @test g´(0, o = 1)[] == g(0, o = 1)[]
    # two leads from the same g
    glead = LP.honeycomb() |> onsite(4) - hopping(1) |> supercell(4,2) |> supercell((0,-1))|> greenfunction(GS.Schur(boundary = 0));
    g = LP.honeycomb() |> onsite(4) - hopping(1) |> supercell(4,5) |> supercell |>
       attach(glead, region = r -> SA[-√3/2,1/2]' * r > 3.5, reverse = true) |>
       attach(glead, region = r -> SA[-√3/2,1/2]' * r < 0, reverse = false) |> greenfunction;
    @test g.contacts.selfenergies[2].solver.hlead[(0,)] === g.contacts.selfenergies[1].solver.hlead[(0,)]
    @test g.contacts.selfenergies[2].solver.hlead[(-1,)] === g.contacts.selfenergies[1].solver.hlead[(-1,)]
    @test g.contacts.selfenergies[2].solver.hlead[(1,)] === g.contacts.selfenergies[1].solver.hlead[(1,)]

    # ensure full dealiasing of lattices in attach
    model = hopping(SA[1 0; 0 -1]) + @onsite((; µ = 0) -> SA[-µ 0; 0 µ])
    h = LP.linear() |> hamiltonian(model, orbitals = 2)
    glead = h |> greenfunction(GS.Schur(boundary = 0))
    g = h |> attach(glead, cells = 1) |> greenfunction(GS.Schur(boundary = 0));
    @test sites(lattice(h)) == [SA[0.0]]

    # test unflat of OrbitalSliceMatrix
    lat = LP.linear()
    g = combine(lat, translate(lat, SA[0.5])) |> hamiltonian(onsite(I) - hopping(I), orbitals = (1, 2)) |> greenfunction
    gmat = g(0.0)[]
    @test unflat(gmat) isa Matrix{<:SubArray}
    g = combine(lat, translate(lat, SA[0.5])) |> hamiltonian(onsite(I) - hopping(I), orbitals = 2) |> greenfunction
    gmat = g(0.0)[]
    @test unflat(SMatrix{2,2}, gmat) isa Matrix{SMatrix{2,2,ComplexF64,4}}

    # check minimal_callsafe_copy for 2D Schur
    g = LP.square() |> supercell(1,3) |> @onsite((; mu = 0) -> mu) - hopping(1) |> greenfunction(GS.Schur());
    gs = g[cells = 1]
    gs´ = Quantica.minimal_callsafe_copy(gs)
    @test Quantica.call!(gs, 0.2; q = 2) !== Quantica.call!(gs´, 0.2; q = 2)
    @test Quantica.call!(gs, 0.2; q = 2) === Quantica.call!(gs, 0.2; q = 2)
end

using Distributed; addprocs(1) # for Serialization below
@everywhere using Quantica

@testset "OrbitalSliceArray serialization" begin
    g = LP.linear() |> supercell(4) |> supercell |> hamiltonian(hopping(I), orbitals = 2) |> greenfunction
    m = g(0.2)[cells = 0]
    @test parent(2 * m) ≈ 2 * parent(m)
    v = serialize(m)
    @test v === parent(m)
    @test deserialize(m, v) === m
    m = g(0.2)[diagonal(cells = 0)]
    v = serialize(m)
    @test v === parent(m).diag
    @test deserialize(m, v) === m
    m = g(0.2)[sitepairs(range = 1)]
    v = serialize(m)
    @test v === Quantica.nonzeros(parent(m))
    @test deserialize(m, v) === m

    m = g(0.2)[(; cells = 0), (; cells = 0, region = r -> r[1] < 2)]
    m´ = g(0.2)[cells = 0]
    v = serialize(m)
    @test_throws ArgumentError deserialize(m´, v)

    # issue #327
    g = LP.linear() |> hopping(1) |> attach(nothing, cells = 0) |> greenfunction
    @test remotecall_fetch(g[1], 2, 0) isa OrbitalSliceMatrix

    # array serialization
    mat = rand(ComplexF64, 3, 4)
    v = vec(serialize(Float64, mat))
    mat´ = deserialize(mat, v)
    @test mat == mat´
    mat´[1,1] = 1
    @test mat[1,1] == 1   # although mat !== mat´, their underlying data is the same
end
