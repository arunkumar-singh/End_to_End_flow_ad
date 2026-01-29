import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


def get_rect_corners(x_center, y_center, psi, length, width):
    l2 = length / 2.0
    w2 = width / 2.0
    corners_local = np.array([[l2, w2], [l2, -w2], [-l2, -w2], [-l2, w2]])
    c, s = np.cos(psi), np.sin(psi)
    R = np.array([[c, -s], [s, c]])
    return (R @ corners_local.T).T + np.array([x_center, y_center])


def plot_sample(idx, data, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    x_ego = data["x_ego"][idx]
    y_ego = data["y_ego"][idx]

    def plot_lane_scalar(lane_array, label):
        if lane_array is None:
            return
        val = lane_array[idx]
        ax.axhline(y=float(val), color="k", linewidth=2, linestyle="-", label=label)

    plot_lane_scalar(data["lane_ub"], "Lane")
    plot_lane_scalar(data["lane_lb"], "")

    ax.plot(
        data["gt_traj_x"][idx],
        data["gt_traj_y"][idx],
        "g-",
        linewidth=2,
        label="GT Traj",
    )

    if "x_obs" in data:
        for o in range(data["x_obs"].shape[1]):
            ox = data["x_obs"][idx, o]
            oy = data["y_obs"][idx, o]
            opsi = data["psi_obs"][idx, o]
            ol = data["dim_x_obs"][idx, o]
            ow = data["dim_y_obs"][idx, o]

            if ol > 0.1:
                corners = get_rect_corners(ox, oy, opsi, ol, ow)
                ax.add_patch(
                    Polygon(
                        corners,
                        closed=True,
                        facecolor="blue",
                        edgecolor="black",
                        alpha=0.3,
                        label="Obstacle" if o == 0 else None,
                    )
                )

    ego_corners = get_rect_corners(x_ego, y_ego, data["psi_ego"][idx], 4.5, 2.0)
    ax.add_patch(
        Polygon(
            ego_corners,
            closed=True,
            facecolor="green",
            edgecolor="black",
            alpha=0.7,
            label="Ego",
        )
    )

    ax.set_aspect("equal")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, linestyle="--", alpha=0.5)

    ax.set_xlim(-5, 80)
    ax.set_ylim(-20, 20)

    ax.set_title(f"Sample {idx}")
