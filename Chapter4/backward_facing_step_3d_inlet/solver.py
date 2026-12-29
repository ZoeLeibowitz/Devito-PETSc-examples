import os
from itertools import product

import numpy as np

from devito import (Grid, TimeFunction, Function, Eq, Operator,
                    configuration, SubDomain, Derivative, switchconfig)
from devito.symbolics import retrieve_functions
from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'

PetscInitialize()


class Region(SubDomain):

    # A SubDomain from its name and its extent in each Dimension

    def __init__(self, name, extents, grid):
        self.name = name
        self.extents = extents
        super().__init__(grid=grid)

    def define(self, dimensions):
        return dict(zip(dimensions, self.extents))


def mirror(eq, t, subdomain, dim, boundary, side, odd):

    # Replace the points beyond a boundary by their mirror image across it. side is -1
    # for a boundary at the start of dim and 1 at the end. The fields named in odd
    # change sign (zero on the boundary) and the others do not (zero normal derivative)
    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    mapper = {}
    for f in retrieve_functions(lhs - rhs):
        ind = f.indices[f.dimensions.index(dim)]
        if side*(ind - boundary).as_coeff_Mul()[0] > 0:
            image = f.subs({ind: 2*boundary - ind})
            mapper[f] = -image if f.name in odd else image
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def duct(y, z, height, half_width):

    # Fully developed flow in a rectangular duct, with y measured from its floor and z
    # from its middle. It is not scaled
    k = np.pi*np.arange(1, 400, 2)/height
    y, z = y[:, None, None], z[None, :, None]
    # cosh(k*z)/cosh(k*half_width), written so that it does not overflow
    ratio = (np.exp(k*(z - half_width))*(1. + np.exp(-2.*k*z))
             / (1. + np.exp(-2.*k*half_width)))
    return (np.sin(k*y)*(1. - ratio)/k**3).sum(axis=-1)


def make_solver(nx, ny, nz, j_step, i_step, re, dt_val):

    # Adams-Bashforth 2 for convection, Crank-Nicolson for diffusion
    so = 2

    # Lengths are scaled by twice the inlet height h_in, so h_in = 0.5 and re is the
    # Reynolds number of Armaly et al. The top of the step is the node j_step, so the
    # step height h follows from the grid. The face of the step is the node i_step, with
    # an inlet channel i_step cells long before it, above the step. The channel after
    # the step is 30h long, the whole channel is 36.735h wide, and z goes from the
    # symmetry plane in the middle of it to the side wall
    h_in = 0.5
    dy = h_in/(ny - 1 - j_step)
    h = j_step*dy
    x_extent = 30.*h + i_step*30.*h/(nx - 1 - i_step)
    y_extent = h + h_in
    z_extent = 36.735*h/2.
    dx = x_extent/(nx - 1)
    dz = z_extent/(nz - 1)

    grid = Grid(shape=(nx, ny, nz), extent=(x_extent, y_extent, z_extent),
                dtype=np.float64)

    x, y, z = grid.dimensions
    hx, hy, hz = x.spacing, y.spacing, z.spacing

    # The fields that are zero on each boundary, where they do not have points. The
    # others have zero normal derivative
    odd_left = ('v', 'w')
    odd_outflow = ('phi',)
    odd_wall_y = ('u', 'w')
    odd_symmetry = ()
    odd_side_wall = ('u', 'v')

    # The extent of the points a to b of a Dimension with n points
    def span(n, a, b):
        if a == 0:
            return ('left', b + 1)
        if b == n - 1:
            return ('right', n - a)
        return ('middle', a, n - 1 - b)

    # The boundaries that stencils reach beyond, as the arguments of mirror. Points at
    # the middle of the cells have one in the first and last cells. Points at the nodes
    # do not, except u on the outflow. The top of the step is a wall like the floor, and
    # its face is a wall like the inflow
    left = (x, x, -1, odd_left)
    outflow = (x, x + hx, 1, odd_outflow)
    u_outflow = (x, x, 1, odd_outflow)
    floor = (y, y, -1, odd_wall_y)
    roof = (y, y + hy, 1, odd_wall_y)

    # The channel in x and y is L shaped, so it is split into pieces, each with the
    # points a to b in x and in y and the boundaries its stencils reach beyond. Empty
    # pieces are left out
    def piece(name, xr, yr, *boundaries):
        if xr[0] > xr[1] or yr[0] > yr[1]:
            return []
        return [(name, (span(nx, *xr), span(ny, *yr)), [b for b in boundaries if b])]

    i, j, m, n = i_step, j_step, ny, nx

    # Without an inlet channel, the cells at the start above the step are on the inflow.
    # With one, they are inside the channel
    above = left if i == 0 else None
    # The first cells and nodes of the inlet channel, if there is one
    inflow_cells = (0, 0) if i > 0 else (1, 0)
    face_nodes = (i, i) if i > 0 else (1, 0)

    # Points at the middle of the cells in x and y, phi and w
    xy_cells = (piece('face_floor', (i, i), (0, 0), left, floor)
                + piece('face_low', (i, i), (1, j-1), left)
                + piece('face_high', (i, i), (j, m-3), above)
                + piece('face_roof', (i, i), (m-2, m-2), above, roof)
                + piece('floor', (i+1, n-3), (0, 0), floor)
                + piece('middle', (i+1, n-3), (1, m-3))
                + piece('roof', (i+1, n-3), (m-2, m-2), roof)
                + piece('out_floor', (n-2, n-2), (0, 0), outflow, floor)
                + piece('out_middle', (n-2, n-2), (1, m-3), outflow)
                + piece('out_roof', (n-2, n-2), (m-2, m-2), outflow, roof)
                + piece('in_step', inflow_cells, (j, j), left, floor)
                + piece('in_middle', inflow_cells, (j+1, m-3), left)
                + piece('in_roof', inflow_cells, (m-2, m-2), left, roof)
                + piece('inlet_step', (1, i-1), (j, j), floor)
                + piece('inlet_middle', (1, i-1), (j+1, m-3))
                + piece('inlet_roof', (1, i-1), (m-2, m-2), roof))

    # u, at the nodes in x. The u points on the line of the face of the step, above it,
    # reach the face, where u = 0 is held, so they need no boundary
    xy_u = (piece('face_high', face_nodes, (j, m-3))
            + piece('face_roof', face_nodes, (m-2, m-2), roof)
            + piece('floor', (i+1, n-2), (0, 0), floor)
            + piece('middle', (i+1, n-2), (1, m-3))
            + piece('roof', (i+1, n-2), (m-2, m-2), roof)
            + piece('inlet_step', (1, i-1), (j, j), floor)
            + piece('inlet_middle', (1, i-1), (j+1, m-3))
            + piece('inlet_roof', (1, i-1), (m-2, m-2), roof))
    xy_u_outflow = (piece('out_floor', (n-1, n-1), (0, 0), u_outflow, floor)
                    + piece('out_middle', (n-1, n-1), (1, m-3), u_outflow)
                    + piece('out_roof', (n-1, n-1), (m-2, m-2), u_outflow, roof))

    # v, at the nodes in y. The v points level with the top of the step, after it,
    # reach the top of the step, where v = 0 is held, so they need no boundary
    xy_v = (piece('face_low', (i, i), (1, j-1), left)
            + piece('face_high', (i, i), (j, m-2), above)
            + piece('middle', (i+1, n-3), (1, m-2))
            + piece('out', (n-2, n-2), (1, m-2), outflow)
            + piece('in', inflow_cells, (j+1, m-2), left)
            + piece('inlet', (1, i-1), (j+1, m-2)))

    # In z, the first and last cells reach beyond the symmetry plane and the side wall
    cells_z = [('first', ('left', 1), (z, z, -1, odd_symmetry)),
               ('middle', ('middle', 1, 2), None),
               ('last', ('middle', nz-2, 1), (z, z + hz, 1, odd_side_wall))]
    nodes_z = [('middle', ('middle', 1, 1), None)]

    # A SubDomain for every piece in x and y and part in z, with the boundaries it needs
    def regions(name, xy, z_parts):
        out = []
        for (xy_name, xy_extents, xy_bounds), (z_name, z_extent, z_bound) in product(
                xy, z_parts):
            region = Region('_'.join((name, xy_name, z_name)),
                            xy_extents + (z_extent,), grid)
            out.append((region, xy_bounds + ([z_bound] if z_bound else [])))
        return out

    phi_regions = regions('phi', xy_cells, cells_z)
    u_regions = regions('u', xy_u, cells_z)
    u_outflow_regions = regions('u', xy_u_outflow, cells_z)
    v_regions = regions('v', xy_v, cells_z)
    w_regions = regions('w', xy_cells, nodes_z)

    # The boundaries where u, v or w is prescribed. Inside the step no equations are
    # solved, so the velocities there keep their initial value zero
    first, last = ('left', 1), ('right', 1)
    cx, cy, cz = ('left', nx-1), ('left', ny-1), ('left', nz-1)
    u_step_face = Region('u_step_face', (span(nx, i, i), ('left', j_step), cz), grid)
    u_inflow = Region('u_inflow', (first, ('middle', j_step, 1), cz), grid)
    v_bottom_wall = Region('v_bottom_wall', (cx, first, cz), grid)
    v_top_wall = Region('v_top_wall', (cx, last, cz), grid)
    w_symmetry = Region('w_symmetry', (cx, cy, first), grid)
    w_side_wall = Region('w_side_wall', (cx, cy, last), grid)
    v_step_top = ([Region('v_step_top', (span(nx, 0, i-1), span(ny, j, j), cz), grid)]
                  if i > 0 else [])

    # The points in the channel, for the velocity correction
    all_z = [('all', cz, None)]
    update_u_xy = (piece('channel', (i+1, n-2), (0, m-2))
                   + piece('outflow', (n-1, n-1), (0, m-2), u_outflow)
                   + piece('face', face_nodes, (j, m-2))
                   + piece('inlet', (1, i-1), (j, m-2)))
    update_v_xy = (piece('channel', (i, n-2), (1, m-2))
                   + piece('inlet', (0, i-1), (j+1, m-2)))
    update_w_xy = (piece('channel', (i, n-2), (0, m-2))
                   + piece('inlet', (0, i-1), (j, m-2)))

    # eq on each SubDomain of t, with its ghost points replaced
    def on_regions(eq, t, t_regions):
        eqs = []
        for region, boundaries in t_regions:
            eq_region = Eq(eq.lhs, eq.rhs, subdomain=region)
            for boundary in boundaries:
                eq_region = mirror(eq_region, t, region, *boundary)
            eqs.append(eq_region)
        return eqs

    # The time step of u.dt, whose value is given to op.apply
    dt = grid.time_dim.spacing

    # AB2 needs u, v and w at time levels n and n-1
    time_order = 2

    def velocity(name, staggered):
        return TimeFunction(name=name, grid=grid, space_order=so, time_order=time_order,
                            staggered=staggered)

    u = velocity('u', (y, z))
    v = velocity('v', (x, z))
    w = velocity('w', (x, y))
    phi = Function(name='phi', grid=grid, space_order=so, staggered=(x, y, z))

    # The inflow at the u points above the step, with a maximum of 1.5
    y_in = (np.arange(j_step, ny-1) + 0.5)*dy
    z_in = (np.arange(nz-1) + 0.5)*dz
    u_max = duct(np.array([h_in/2.]), np.array([0.]), h_in, z_extent)
    u_in = 1.5*duct(y_in - h, z_in, h_in, z_extent)/u_max
    profile = Function(name='profile', grid=grid, space_order=so, staggered=(y, z))
    profile.data[0, j_step:ny-1, :nz-1] = u_in

    # Convection in the conservative form. The zeroth order Derivatives average each
    # velocity to the cell centres, for uu, vv and ww, and to the middle of the cell
    # edges, for uv, uw and vw
    def flux(u, v, w):
        def average(f, dim, point):
            return Derivative(f, (dim, 0), x0={dim: point})

        uu = average(u, x, x + hx/2)**2
        vv = average(v, y, y + hy/2)**2
        ww = average(w, z, z + hz/2)**2
        uv = average(u, y, y)*average(v, x, x)
        uw = average(u, z, z)*average(w, x, x)
        vw = average(v, z, z)*average(w, y, y)

        def forward(f, dim, spacing):
            return (f.subs({dim: dim + spacing}) - f)/spacing

        def backward(f, dim, spacing):
            return (f - f.subs({dim: dim - spacing}))/spacing

        H_u = backward(uu, x, hx) + forward(uv, y, hy) + forward(uw, z, hz)
        H_v = forward(uv, x, hx) + backward(vv, y, hy) + forward(vw, z, hz)
        H_w = forward(uw, x, hx) + forward(vw, y, hy) + backward(ww, z, hz)

        # The conservative form of H_u includes u*(du/dx + dv/dy + dw/dz). On the outflow
        # du/dx = 0 is imposed, so the rest of that term does not cancel. Subtracting it
        # leaves v*du/dy + w*du/dz
        H_u_outflow = H_u - u*(forward(average(v, x, x), y, hy)
                               + forward(average(w, x, x), z, hz))
        return H_u, H_v, H_w, H_u_outflow

    # The convective terms at time levels n and n-1
    H_u, H_v, H_w, H_u_outflow = flux(u, v, w)
    H_u_b, H_v_b, H_w_b, H_u_outflow_b = flux(u.backward, v.backward, w.backward)

    # Diffusion, Crank-Nicolson
    diff_u = (1./(2.*re))*(u.laplace + u.forward.laplace)
    diff_v = (1./(2.*re))*(v.laplace + v.forward.laplace)
    diff_w = (1./(2.*re))*(w.laplace + w.forward.laplace)

    # The predictor
    eq_u_tent = Eq(u.dt, -(3./2.)*H_u + (1./2.)*H_u_b + diff_u)
    eq_u_outflow = Eq(u.dt, -(3./2.)*H_u_outflow + (1./2.)*H_u_outflow_b + diff_u)
    eq_v_tent = Eq(v.dt, -(3./2.)*H_v + (1./2.)*H_v_b + diff_v)
    eq_w_tent = Eq(w.dt, -(3./2.)*H_w + (1./2.)*H_w_b + diff_w)

    # Evaluated at the target phi, so the divergence is at the cell centres
    div = u.forward.dx + v.forward.dy + w.forward.dz

    eq_phi = Eq(phi.laplace, (1./dt)*div)

    # u BCs (tent)
    bc_u_tent = [EssentialBC(u.forward, profile, subdomain=u_inflow)]
    bc_u_tent += [EssentialBC(u.forward, 0, subdomain=u_step_face)]

    # u is an unknown on the outflow. Its equations there are multiplied by one half,
    # which keeps the matrix symmetric
    u_tent = on_regions(eq_u_tent, u, u_regions)
    u_tent += [Eq(0.5*eq.lhs, 0.5*eq.rhs, subdomain=eq.subdomain)
               for eq in on_regions(eq_u_outflow, u, u_outflow_regions)]

    u_tent_solve = petscsolve(u_tent + bc_u_tent, u.forward,
                              options_prefix='utent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # v BCs (tent)
    bc_v_tent = [EssentialBC(v.forward, 0, subdomain=v_top_wall)]
    bc_v_tent += [EssentialBC(v.forward, 0, subdomain=v_bottom_wall)]
    bc_v_tent += [EssentialBC(v.forward, 0, subdomain=sd) for sd in v_step_top]

    v_tent = on_regions(eq_v_tent, v, v_regions)

    v_tent_solve = petscsolve(v_tent + bc_v_tent, v.forward,
                              options_prefix='vtent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # w BCs (tent)
    bc_w_tent = [EssentialBC(w.forward, 0, subdomain=w_symmetry)]
    bc_w_tent += [EssentialBC(w.forward, 0, subdomain=w_side_wall)]

    w_tent = on_regions(eq_w_tent, w, w_regions)

    w_tent_solve = petscsolve(w_tent + bc_w_tent, w.forward,
                              options_prefix='wtent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # phi BCs, phi = 0 on the outflow, so the system is not singular, and homogeneous
    # Neumann on every other boundary
    # petscsolve multiplies each equation by the volume of a cell, so the final div V
    # is dt/(dx*dy*dz) times the residual. This ksp_atol lets the solve stop once |div V|
    # is at most 1e-8 in every cell
    atol = 1e-8*dx*dy*dz/dt_val
    pressure_solve = petscsolve(on_regions(eq_phi, phi, phi_regions), phi,
                                options_prefix='pressure_solve',
                                solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7,
                                                   'ksp_atol': atol})

    # Velocity correction. Its stencil reaches ghost points only on the outflow, where it
    # uses phi = 0. Every other boundary keeps the values imposed in the predictor
    update_u = on_regions(Eq(u.forward, u.forward - dt*phi.dx), u,
                          regions('update_u', update_u_xy, all_z))
    update_v = on_regions(Eq(v.forward, v.forward - dt*phi.dy), v,
                          regions('update_v', update_v_xy, all_z))
    update_w = on_regions(Eq(w.forward, w.forward - dt*phi.dz), w,
                          regions('update_w', update_w_xy, nodes_z))

    exprs = [u_tent_solve, v_tent_solve, w_tent_solve, pressure_solve]
    exprs += update_u + update_v + update_w

    with switchconfig(language='petsc'):
        op = Operator(exprs)

    rank = grid.comm.rank if configuration['mpi'] else 0

    # x is measured from the face of the step
    x_coord = np.linspace(0, x_extent, nx)
    x_coord -= x_coord[i_step]
    y_coord = np.linspace(0, y_extent, ny)
    z_coord = np.linspace(0, z_extent, nz)

    def run_to_steady_state(tol=1e-7, t_max=500., check_every=200, latest=None):

        # Start from the inflow profile along the whole channel, which is divergence
        # free, in all three time buffers
        u.data[:] = 0.
        u.data[:, :, j_step:ny-1, :nz-1] = u_in
        v.data[:] = 0.
        w.data[:] = 0.
        phi.data[:] = 0.

        max_steps = int(t_max/dt_val)
        n_slots = time_order + 1
        step = 0
        res = np.inf
        c = c_max = 0.
        history = []

        # Run in chunks until the steady state residual is below tol. The residual is the
        # largest change in u, v or w over the last time step, divided by the step
        while step < max_steps and res > tol:
            chunk = min(check_every, max_steps - step)
            op.apply(time_m=step, time_M=step + chunk - 1, dt=dt_val)
            step += chunk

            u_g = u.data_gather(rank=0)
            v_g = v.data_gather(rank=0)
            w_g = w.data_gather(rank=0)
            if rank == 0:
                # The last two time levels, at the points in the channel only
                new, prev = step % n_slots, (step - 1) % n_slots
                u_new, u_prev = (u_g[i][:, :ny-1, :nz-1] for i in (new, prev))
                v_new, v_prev = (v_g[i][:nx-1, :, :nz-1] for i in (new, prev))
                w_new, w_prev = (w_g[i][:nx-1, :ny-1, :] for i in (new, prev))
                res = max(np.abs(u_new - u_prev).max(), np.abs(v_new - v_prev).max(),
                          np.abs(w_new - w_prev).max())/dt_val

                # The Courant number, with the velocities averaged to the cell centres
                u_c = (u_new[:-1] + u_new[1:])/2
                v_c = (v_new[:, :-1] + v_new[:, 1:])/2
                w_c = (w_new[:, :, :-1] + w_new[:, :, 1:])/2
                c = (np.abs(u_c)*dt_val/dx + np.abs(v_c)*dt_val/dy
                     + np.abs(w_c)*dt_val/dz).max()
                c_max = max(c_max, c)
                history.append((step*dt_val, float(res), float(c)))
                print(f't={step*dt_val:.3f} step={step} residual={res:.3e} '
                      f'Courant={c:.3f}', flush=True)

                # The last two time levels, to look at the flow before the run ends
                if latest is not None:
                    np.savez(latest, u=u_new, v=v_new, w=w_new, u_prev=u_prev,
                             v_prev=v_prev, w_prev=w_prev, t=step*dt_val)

            # Every rank needs these to decide whether to stop
            if configuration['mpi']:
                res, c = grid.comm.bcast((res, c), root=0)

            # A solution that blows up can stop changing, so the residual alone would
            # not catch it. This also catches NaNs
            if not c < 1.:
                raise RuntimeError(f'Courant number {c:.3g} at step {step}, '
                                   'try a smaller time step')

        phi_g = phi.data_gather(rank=0)
        if rank != 0:
            return None

        info = dict(h=h, dt=dt_val, steps=step, t=step*dt_val, residual=float(res),
                    courant_max=float(c_max), history=history)
        return (x_coord, y_coord, z_coord, np.array(u_new), np.array(v_new),
                np.array(w_new), np.array(phi_g[:nx-1, :ny-1, :nz-1]), info)

    return run_to_steady_state
