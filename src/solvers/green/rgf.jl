#| export
function rgf_right!(D::Vector{Matrix{T}}, U, L) where {T}
    work = Matrix{T}(undef, 0, 0)
    for k in length(D):-1:1
        b = D[k]
        if k < length(D)
            u = U[k]
            if size(work) != size(u)
                work = similar(u)
            end
            mul!(work, u, D[k + 1])
            mul!(b, work, L[k], -one(T), one(T))
        end
        f = lu!(b; check = false)
        issuccess(f) || return k
        r = Matrix{T}(I, size(b))
        D[k] = ldiv!(f, r)
    end
    return 0
end

#| export
function rgf_next_diagonal(r, l, prev, u)
    rl = similar(l)
    left = similar(l)
    right = similar(u)
    mul!(rl, r, l)
    mul!(left, rl, prev)
    mul!(right, u, r)
    g = copy(r)
    T = eltype(r)
    mul!(g, left, right, one(T), one(T))
    return g
end

#| export
function rgf_forward_offdiagonal(r, l, prev)
    rl = similar(l)
    mul!(rl, r, l)
    g = similar(r, size(r, 1), size(prev, 2))
    T = eltype(r)
    mul!(g, rl, prev, -one(T), zero(T))
    return g
end

#| export
function rgf_reverse_offdiagonal(prev, u, r)
    ur = similar(u)
    mul!(ur, u, r)
    g = similar(r, size(prev, 1), size(r, 2))
    T = eltype(r)
    mul!(g, prev, ur, -one(T), zero(T))
    return g
end

#| export
############################################################################################
# Recursive Green solver
#region

struct RGFLayout
    groups::Vector{Vector{Int}}  # augmented orbital indices of each slice
    sliceof::Vector{Int}       # physical orbital to slice
    within::Vector{Int}        # physical orbital to local index
    diagonalptrs::Vector{Vector{NTuple{2,Int}}}  # CSC pointer, dense linear index
    upperptrs::Vector{Vector{NTuple{2,Int}}}
    lowerptrs::Vector{Vector{NTuple{2,Int}}}
end

struct AppliedRGFGreenSolver{C,M<:BlockSparseMatrix} <: AppliedGreenSolver
    invgreen::M   # aliases parent Hamiltonian and contacts
    ωdiag::Vector{C}
    layout::RGFLayout
    contactinds::Vector{Vector{Int}}
    mergedinds::Vector{Int}
end

struct RGFGreenSlicer{C,W} <: GreenSlicer{C}
    right::Vector{Matrix{W}}
    upper::Vector{Matrix{W}}
    lower::Vector{Matrix{W}}
    diagonal::Vector{Matrix{W}}
    sliceof::Vector{Int}
    within::Vector{Int}
    contactinds::Vector{Vector{Int}}
    mergedinds::Vector{Int}
end

#region ## Partition ##

function rgf_site_groups(groups, nsites)
    !(groups isa Number) && applicable(iterate, groups) ||
        argerror("RGF slices must be a collection of site groups, got $groups")
    seen = falses(nsites)
    slices = Vector{Int}[]
    for group in groups
        !(group isa Number) && applicable(iterate, group) ||
            argerror("Each RGF slice must be a collection of site indices, got $group")
        inds = Int[]
        for i in group
            i isa Integer && !(i isa Bool) && 1 <= i <= nsites ||
                argerror("Invalid RGF slice site index $i, expected an integer in 1:$nsites")
            seen[i] && argerror("RGF slices include site $i more than once")
            seen[i] = true
            push!(inds, i)
        end
        isempty(inds) && argerror("RGF slices cannot contain an empty site group")
        push!(slices, inds)
    end
    omitted = findfirst(!, seen)
    isnothing(omitted) || argerror("RGF slices omit site $omitted")
    return slices
end

function rgf_site_adjacency(H)
    neighbors = [Int[] for _ in axes(H, 2)]
    rows = rowvals(H)
    for j in axes(H, 2), ptr in nzrange(H, j)
        i = rows[ptr]
        i == j && continue
        push!(neighbors[i], j)
        push!(neighbors[j], i)
    end
    return neighbors
end

function rgf_breadth_first_slices(H, contacts)
    neighbors = rgf_site_adjacency(H)
    contactsites = falses(length(neighbors))
    if !isempty(contacts)
        for i in siteindices(only(cellsdict(contacts, 1)))
            contactsites[i] = true
        end
    end
    found = falses(length(neighbors))
    layers = zeros(Int, length(neighbors))
    component, queue = Int[], Int[]
    slices = Vector{Int}[]
    for root in eachindex(neighbors)
        found[root] && continue
        empty!(component)
        empty!(queue)
        push!(component, root)
        found[root] = true
        # Discover the component so that all its first-contact sites can seed the BFS.
        for i in component
            contactsites[i] && push!(queue, i)
            for j in neighbors[i]
                found[j] && continue
                found[j] = true
                push!(component, j)
            end
        end
        isempty(queue) && push!(queue, root)
        for i in queue
            layers[i] = 1
        end
        offset = length(slices)
        for i in queue
            k = offset + layers[i]
            k > length(slices) && push!(slices, Int[])
            push!(slices[k], i)
            for j in neighbors[i]
                iszero(layers[j]) || continue
                layers[j] = layers[i] + 1
                push!(queue, j)
            end
        end
    end
    return slices
end

function rgf_orbital_maps(groups, norbs)
    sliceof, within = zeros(Int, norbs), zeros(Int, norbs)
    rgf_map_orbitals!(sliceof, within, groups)
    return sliceof, within
end

function rgf_map_orbitals!(sliceof, within, groups)
    for (k, group) in enumerate(groups), (l, i) in enumerate(group)
        sliceof[i], within[i] = k, l
    end
    return nothing
end

function rgf_place_auxiliary!(groups, invgreen, sliceof, nphysical)
    A = matrix(invgreen)
    anchors = fill(typemax(Int), size(A, 1) - nphysical)
    rows = rowvals(A)
    for j in axes(A, 2), ptr in nzrange(A, j)
        i = rows[ptr]
        if i <= nphysical < j
            k = j - nphysical
            anchors[k] = min(anchors[k], sliceof[i])
        elseif j <= nphysical < i
            k = i - nphysical
            anchors[k] = min(anchors[k], sliceof[j])
        end
    end
    # Each physical-to-auxiliary MatrixBlock declares one contact's auxiliary orbitals.
    for block in blocks(invgreen)
        is, js = blockrows(block), blockcols(block)
        (isempty(is) || isempty(js)) && continue
        first(is) <= nphysical < first(js) || continue
        k = minimum(j -> anchors[j - nphysical], js)
        if k == typemax(Int)
            k = minimum(i -> sliceof[i], is)
        end
        append!(groups[k], js)
    end
    return groups
end

function rgf_merge_spanning(A, groups, sliceof)
    mergeend = collect(eachindex(groups))
    rows = rowvals(A)
    for j in axes(A, 2), ptr in nzrange(A, j)
        lo, hi = minmax(sliceof[rows[ptr]], sliceof[j])
        hi > lo + 1 && (mergeend[lo] = max(mergeend[lo], hi))
    end
    mergeend == eachindex(groups) && return groups
    merged = Vector{Int}[]
    stop = 0
    for k in eachindex(groups)
        if k > stop
            stop = mergeend[k]
            push!(merged, stop == k ? groups[k] : copy(groups[k]))
        else
            stop = max(stop, mergeend[k])
            append!(last(merged), groups[k])
        end
    end
    return merged
end

#endregion

#region ## Sparse assembly ##

function rgf_inverse_green(h::AbstractHamiltonian0D{T}, contacts) where {T}
    hdim = flatsize(h)
    haxis = 1:hdim
    ωdiag = zeros(Complex{T}, hdim)
    ωblock = MatrixBlock(Diagonal(ωdiag), haxis, haxis)
    hblock = MatrixBlock(call!_output(h), haxis, haxis)
    invgreen, contactinds, mergedinds = inverse_green_mat((ωblock, -hblock), hdim, contacts)
    return invgreen, ωdiag, contactinds, mergedinds
end

function rgf_initial_layout(invgreen, groups, nphysical)
    A = matrix(invgreen)
    sliceof, within = rgf_orbital_maps(groups, size(A, 1))
    if nphysical < size(A, 1)
        rgf_place_auxiliary!(groups, invgreen, sliceof, nphysical)
        rgf_map_orbitals!(sliceof, within, groups)
    end
    merged = rgf_merge_spanning(A, groups, sliceof)
    merged === groups || rgf_map_orbitals!(sliceof, within, merged)
    return rgf_layout(A, merged, nphysical, sliceof, within)
end

function rgf_layout(A, groups, nphysical, sliceof, within)
    diagonalptrs = [NTuple{2,Int}[] for _ in groups]
    upperptrs = [NTuple{2,Int}[] for _ in 1:(length(groups) - 1)]
    lowerptrs = [NTuple{2,Int}[] for _ in upperptrs]
    rows = rowvals(A)
    for j in axes(A, 2), ptr in nzrange(A, j)
        i = rows[ptr]
        ki, kj = sliceof[i], sliceof[j]
        index = within[i] + (within[j] - 1) * length(groups[ki])
        if ki == kj
            push!(diagonalptrs[ki], (ptr, index))
        elseif ki + 1 == kj
            push!(upperptrs[ki], (ptr, index))
        elseif kj + 1 == ki
            push!(lowerptrs[kj], (ptr, index))
        else
            internalerror("RGF layout contains a coupling between nonadjacent slices")
        end
    end
    resize!(sliceof, nphysical)
    resize!(within, nphysical)
    return RGFLayout(groups, sliceof, within, diagonalptrs, upperptrs, lowerptrs)
end

function rgf_scatter!(blocks, ptrs, values)
    for (block, blockptrs) in zip(blocks, ptrs)
        for (ptr, index) in blockptrs
            @inbounds block[index] = values[ptr]
        end
    end
    return blocks
end

function rgf_blocks(::Type{C}, A, layout) where {C}
    (; groups, diagonalptrs, upperptrs, lowerptrs) = layout
    widths = length.(groups)
    bonds = 1:(length(widths) - 1)
    D = [zeros(C, w, w) for w in widths]
    U = [zeros(C, widths[k], widths[k + 1]) for k in bonds]
    L = [zeros(C, widths[k + 1], widths[k]) for k in bonds]
    values = nonzeros(A)
    rgf_scatter!(D, diagonalptrs, values)
    rgf_scatter!(U, upperptrs, values)
    rgf_scatter!(L, lowerptrs, values)
    return D, U, L
end

#endregion

#region ## Solver API ##

needs_omega_shift(::AppliedRGFGreenSolver) = true

function rgf_apply(groups, h::AbstractHamiltonian0D, contacts::Contacts)
    bs = blockstructure(h)
    sites = if isnothing(groups) || ismissing(groups)
        rgf_breadth_first_slices(h[unflat()], contacts)
    else
        rgf_site_groups(groups, unflatsize(bs))
    end
    orbitals = [[j for i in group for j in flatrange(bs, i)] for group in sites]
    invgreen, ωdiag, contactinds, mergedinds = rgf_inverse_green(h, contacts)
    layout = rgf_initial_layout(invgreen, orbitals, length(ωdiag))
    return AppliedRGFGreenSolver(invgreen, ωdiag, layout, contactinds, mergedinds)
end

rgf_apply(groups, h::AbstractHamiltonian, contacts::Contacts) =
    argerror("RGF requires a finite (0D) Hamiltonian")

function minimal_callsafe_copy(s::AppliedRGFGreenSolver, parentham, parentcontacts)
    invgreen, ωdiag, contactinds, mergedinds = rgf_inverse_green(parentham, parentcontacts)
    return AppliedRGFGreenSolver(invgreen, ωdiag, s.layout, contactinds, mergedinds)
end

function build_slicer(s::AppliedRGFGreenSolver{C}, g, ω, Σblocks, contactorbitals; params...) where {C}
    (; invgreen, ωdiag, layout, contactinds, mergedinds) = s
    call!(parent(g); params...)
    fill!(ωdiag, ω)
    update!(invgreen)
    A = matrix(invgreen)
    nphysical = length(ωdiag)
    W = promote_type(C, ComplexF64)

    while true
        D, U, L = rgf_blocks(W, A, layout)
        k = rgf_right!(D, U, L)
        if iszero(k)
            (; sliceof, within) = layout
            return RGFGreenSlicer{C,W}(
                D, U, L, Matrix{W}[], sliceof, within, contactinds, mergedinds
            )
        elseif k == 1
            argerror("Encountered a singular G⁻¹(ω) at ω = $ω, cannot factorize")
        end

        groups = copy(layout.groups)
        groups[k - 1] = vcat(groups[k - 1], groups[k])
        deleteat!(groups, k)
        sliceof, within = rgf_orbital_maps(groups, size(A, 1))
        layout = rgf_layout(A, groups, nphysical, sliceof, within)
    end
end

#endregion

#endregion

#| export
############################################################################################
# RGF block reconstruction and indexing
#region

function rgf_diagonal(s::RGFGreenSlicer, k)
    (; right, upper, lower, diagonal) = s
    k == 1 && return first(right)
    isempty(diagonal) && push!(diagonal, first(right))
    for n in length(diagonal)+1:k
        g = rgf_next_diagonal(right[n], lower[n-1], last(diagonal), upper[n-1])
        push!(diagonal, g)
    end
    return diagonal[k]
end

# Group positions in a selection by slice, preserving the original output indices.
function rgf_positions(sliceof, inds)
    positions = Dict{Int,Vector{Int}}()
    for (i, orb) in enumerate(inds)
        push!(get!(Vector{Int}, positions, sliceof[orb]), i)
    end
    return positions
end

function rgf_gather!(out, block, rowpos, colpos, rows, cols, within)
    for j in colpos, i in rowpos
        out[i,j] = block[within[rows[i]], within[cols[j]]]
    end
    return out
end

function rgf_slice(s::RGFGreenSlicer{C}, rows, cols) where {C}
    (; right, upper, lower, sliceof, within) = s
    out = Matrix{C}(undef, length(rows), length(cols))
    isempty(out) && return out
    rowpos = rgf_positions(sliceof, rows)
    colpos = rgf_positions(sliceof, cols)
    lastrow, lastcol = maximum(keys(rowpos)), maximum(keys(colpos))

    # A source on slice j supplies its diagonal and all requested slices below it.
    for (j, js) in colpos
        j > lastrow && continue
        block = rgf_diagonal(s, j)
        haskey(rowpos, j) && rgf_gather!(out, block, rowpos[j], js, rows, cols, within)
        for i in j+1:lastrow
            block = rgf_forward_offdiagonal(right[i], lower[i-1], block)
            haskey(rowpos, i) && rgf_gather!(out, block, rowpos[i], js, rows, cols, within)
        end
    end

    # The other retarded direction uses the upper bond, even for complex self-energies.
    for (i, is) in rowpos
        i >= lastcol && continue
        block = rgf_diagonal(s, i)
        for j in i+1:lastcol
            block = rgf_reverse_offdiagonal(block, upper[j-1], right[j])
            haskey(colpos, j) && rgf_gather!(out, block, is, colpos[j], rows, cols, within)
        end
    end
    return out
end

function unitcellinds_contacts(s::RGFGreenSlicer, i::Integer)
    inds = s.contactinds
    1 <= i <= length(inds) || argerror("Cannot access contact $i of $(length(inds))")
    return inds[i]
end

unitcellinds_contacts(s::RGFGreenSlicer) = s.contactinds
unitcellinds_contacts_merged(s::RGFGreenSlicer) = s.mergedinds

Base.view(s::RGFGreenSlicer, i::Integer, j::Integer) =
    view(rgf_slice(s, unitcellinds_contacts(s, i), unitcellinds_contacts(s, j)), :, :)

Base.view(s::RGFGreenSlicer, ::Colon, ::Colon) =
    view(rgf_slice(s, s.mergedinds, s.mergedinds), :, :)

Base.getindex(s::RGFGreenSlicer, i::CellOrbitals, j::CellOrbitals) =
    rgf_slice(s, orbindices(i), orbindices(j))

# The LDOS kernel may mix all orbitals of a single site.
function getindex_diag(g::GreenSolution{T,E,L,S}, o::CellOrbitalsGrouped, sym) where {T,E,L,S<:RGFGreenSlicer}
    s = slicer(g)
    (; within, sliceof) = s
    inds = orbindices(o)
    n = length(inds)
    colptr = Vector{Int}(undef, n + 1)
    rowval = Int[]
    nzval = Complex{T}[]
    for rng in orbranges(o)
        block = rgf_diagonal(s, sliceof[inds[first(rng)]])
        for j in rng
            colptr[j] = length(nzval) + 1
            for i in rng
                push!(rowval, i)
                push!(nzval, block[within[inds[i]], within[inds[j]]])
            end
        end
    end
    colptr[end] = length(nzval) + 1
    mat = SparseMatrixCSC(n, n, colptr, rowval, nzval)
    return maybe_symmetrized_matrix(mat, sym)
end

#endregion