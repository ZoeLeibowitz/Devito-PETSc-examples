# The SubDomains of the backward facing step in 3D, with an inlet channel

# figures/3d_u_subdomains.png and figures/3d_u_ghosts.png show those of u

from types import SimpleNamespace

from devito import SubDomain


class Box(SubDomain):

    # A SubDomain from its name and its extent in x, y and z

    def __init__(self, name, x, y, z, grid):
        self.name = name
        self.extents = (x, y, z)
        super().__init__(grid=grid)

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: self.extents[0], y: self.extents[1], z: self.extents[2]}


def make_subdomains(grid, i_step, j_step):

    # The face of the step is the node i_step in x, and its top is the node j_step in y.
    # The inlet and the step need at least two cells, so that no SubDomain is empty
    nx, ny, nz = grid.shape
    assert i_step >= 2 and j_step >= 2

    # The extents in x. A field that is staggered in x (v, w and phi) is at the middle of
    # the cells, so its last points are in the cell before the outflow. u is at the
    # nodes, so its last points are on the outflow
    x_inflow = ('left', 1)
    x_inlet = ('middle', 1, nx-i_step)
    x_face = ('middle', i_step, nx-1-i_step)
    x_channel = ('middle', i_step+1, 2)
    x_last = ('middle', nx-2, 1)
    x_channel_u = ('middle', i_step+1, 1)
    x_outflow_u = ('right', 1)

    # The extents in y, for the fields staggered in y (u, w and phi). The lowest row in
    # the inlet is on top of the step
    y_floor = ('left', 1)
    y_middle = ('middle', 1, 2)
    y_roof = ('middle', ny-2, 1)
    y_below_step_top = ('middle', 1, ny-j_step)
    y_above_step_top = ('middle', j_step, 2)
    y_inlet_floor = ('middle', j_step, ny-1-j_step)
    y_inlet_middle = ('middle', j_step+1, 2)

    # The extents in y for v, which is at the nodes in y
    y_middle_v = ('middle', 1, 1)
    y_above_step_top_v = ('middle', j_step, 1)
    y_inlet_v = ('middle', j_step+1, 1)

    # The extents in z, for the fields staggered in z (u, v and phi). z goes from the
    # symmetry plane to the side wall
    z_first = ('left', 1)
    z_middle = ('middle', 1, 2)
    z_last = ('middle', nz-2, 1)

    # The extent in z for w, which is at the nodes in z
    z_middle_w = ('middle', 1, 1)

    # All the points inside the channel in one direction
    x_all, y_all, z_all = ('left', nx-1), ('left', ny-1), ('left', nz-1)

    def box(name, x, y, z):
        return Box(name, x, y, z, grid)

    # Three SubDomains with the same extent in x and y, next to the symmetry plane, in
    # the middle, and next to the side wall
    def split_z(name, x, y):
        return [box(f'{name}_first', x, y, z_first),
                box(f'{name}_middle', x, y, z_middle),
                box(f'{name}_last', x, y, z_last)]

    sd = SimpleNamespace()

    # SubDomains of u
    sd.u_inflow = box('u_inflow', x_inflow, ('middle', j_step, 1), z_all)
    sd.u_step_face = box('u_step_face', x_face, ('left', j_step), z_all)

    sd.u_inlet_step = split_z('u_inlet_step', x_inlet, y_inlet_floor)
    sd.u_inlet_middle = split_z('u_inlet_middle', x_inlet, y_inlet_middle)
    sd.u_inlet_roof = split_z('u_inlet_roof', x_inlet, y_roof)

    sd.u_face_high = split_z('u_face_high', x_face, y_above_step_top)
    sd.u_face_roof = split_z('u_face_roof', x_face, y_roof)

    sd.u_floor = split_z('u_floor', x_channel_u, y_floor)
    sd.u_middle = split_z('u_middle', x_channel_u, y_middle)
    sd.u_roof = split_z('u_roof', x_channel_u, y_roof)

    sd.u_out_floor = split_z('u_out_floor', x_outflow_u, y_floor)
    sd.u_out_middle = split_z('u_out_middle', x_outflow_u, y_middle)
    sd.u_out_roof = split_z('u_out_roof', x_outflow_u, y_roof)

    # SubDomains of v
    sd.v_bottom_wall = box('v_bottom_wall', x_all, ('left', 1), z_all)
    sd.v_top_wall = box('v_top_wall', x_all, ('right', 1), z_all)
    sd.v_step_top = box('v_step_top', ('left', i_step), y_inlet_floor, z_all)

    sd.v_in = split_z('v_in', x_inflow, y_inlet_v)
    sd.v_inlet = split_z('v_inlet', x_inlet, y_inlet_v)
    sd.v_face_low = split_z('v_face_low', x_face, y_below_step_top)
    sd.v_face_high = split_z('v_face_high', x_face, y_above_step_top_v)
    sd.v_middle = split_z('v_middle', x_channel, y_middle_v)
    sd.v_out = split_z('v_out', x_last, y_middle_v)

    # SubDomains of w, which is on the symmetry plane and the side wall, so the points
    # between them do not need to be split in z
    sd.w_symmetry = box('w_symmetry', x_all, y_all, ('left', 1))
    sd.w_side_wall = box('w_side_wall', x_all, y_all, ('right', 1))

    sd.w_in_step = box('w_in_step', x_inflow, y_inlet_floor, z_middle_w)
    sd.w_in_middle = box('w_in_middle', x_inflow, y_inlet_middle, z_middle_w)
    sd.w_in_roof = box('w_in_roof', x_inflow, y_roof, z_middle_w)

    sd.w_inlet_step = box('w_inlet_step', x_inlet, y_inlet_floor, z_middle_w)
    sd.w_inlet_middle = box('w_inlet_middle', x_inlet, y_inlet_middle, z_middle_w)
    sd.w_inlet_roof = box('w_inlet_roof', x_inlet, y_roof, z_middle_w)

    sd.w_face_floor = box('w_face_floor', x_face, y_floor, z_middle_w)
    sd.w_face_low = box('w_face_low', x_face, y_below_step_top, z_middle_w)
    sd.w_face_high = box('w_face_high', x_face, y_above_step_top, z_middle_w)
    sd.w_face_roof = box('w_face_roof', x_face, y_roof, z_middle_w)

    sd.w_floor = box('w_floor', x_channel, y_floor, z_middle_w)
    sd.w_middle = box('w_middle', x_channel, y_middle, z_middle_w)
    sd.w_roof = box('w_roof', x_channel, y_roof, z_middle_w)

    sd.w_out_floor = box('w_out_floor', x_last, y_floor, z_middle_w)
    sd.w_out_middle = box('w_out_middle', x_last, y_middle, z_middle_w)
    sd.w_out_roof = box('w_out_roof', x_last, y_roof, z_middle_w)

    # SubDomains of phi, the same as those of w in x and y
    sd.phi_in_step = split_z('phi_in_step', x_inflow, y_inlet_floor)
    sd.phi_in_middle = split_z('phi_in_middle', x_inflow, y_inlet_middle)
    sd.phi_in_roof = split_z('phi_in_roof', x_inflow, y_roof)

    sd.phi_inlet_step = split_z('phi_inlet_step', x_inlet, y_inlet_floor)
    sd.phi_inlet_middle = split_z('phi_inlet_middle', x_inlet, y_inlet_middle)
    sd.phi_inlet_roof = split_z('phi_inlet_roof', x_inlet, y_roof)

    sd.phi_face_floor = split_z('phi_face_floor', x_face, y_floor)
    sd.phi_face_low = split_z('phi_face_low', x_face, y_below_step_top)
    sd.phi_face_high = split_z('phi_face_high', x_face, y_above_step_top)
    sd.phi_face_roof = split_z('phi_face_roof', x_face, y_roof)

    sd.phi_floor = split_z('phi_floor', x_channel, y_floor)
    sd.phi_middle = split_z('phi_middle', x_channel, y_middle)
    sd.phi_roof = split_z('phi_roof', x_channel, y_roof)

    sd.phi_out_floor = split_z('phi_out_floor', x_last, y_floor)
    sd.phi_out_middle = split_z('phi_out_middle', x_last, y_middle)
    sd.phi_out_roof = split_z('phi_out_roof', x_last, y_roof)

    # SubDomains for the velocity correction. It is the same next to the walls as in the
    # middle of the channel, so these are larger, one for each of the inlet channel, the
    # line of u points above the face of the step, the channel after it and the outflow
    x_before_face = ('left', i_step)
    x_after_face = ('middle', i_step, 1)
    y_all_inlet = ('middle', j_step, 1)

    sd.update_u_inlet = box('update_u_inlet', x_inlet, y_all_inlet, z_all)
    sd.update_u_face = box('update_u_face', x_face, y_all_inlet, z_all)
    sd.update_u_channel = box('update_u_channel', x_channel_u, y_all, z_all)
    sd.update_u_outflow = box('update_u_outflow', x_outflow_u, y_all, z_all)

    sd.update_v_inlet = box('update_v_inlet', x_before_face, y_inlet_v, z_all)
    sd.update_v_channel = box('update_v_channel', x_after_face, y_middle_v, z_all)

    sd.update_w_inlet = box('update_w_inlet', x_before_face, y_all_inlet, z_middle_w)
    sd.update_w_channel = box('update_w_channel', x_after_face, y_all, z_middle_w)

    return sd
