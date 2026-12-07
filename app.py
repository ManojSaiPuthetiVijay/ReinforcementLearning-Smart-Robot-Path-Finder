
import streamlit as st
import numpy as np
import joblib

# Load Q-Table
q_table = joblib.load("robot_q_table.pkl")

st.title("Smart Robot Path Finder")

st.write(
    "View the route learned by the robot using Q-Learning."
)

grid_size = 5
start = (0, 0)
goal = (4, 4)
obstacles = [(1, 1), (2, 1), (3, 3)]

# Same action mapping as training
actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

def get_state(position):
    return position[0] * grid_size + position[1]

# Extract learned route
def get_path():
    position = start
    path = [position]
    visited = {position}

    for _ in range(100):
        if position == goal:
            return path, True

        state = get_state(position)

        # Select actions according to Q-values
        ranked_actions = np.argsort(q_table[state])[::-1]

        moved = False

        for action in ranked_actions:
            dr, dc = actions[int(action)]

            new_position = (
                position[0] + dr,
                position[1] + dc
            )

            if not (
                0 <= new_position[0] < grid_size
                and 0 <= new_position[1] < grid_size
            ):
                continue

            if new_position in obstacles or new_position in visited:
                continue

            position = new_position
            path.append(position)
            visited.add(position)
            moved = True
            break

        if not moved:
            return path, False

    return path, position == goal


# Display grid
def display_grid(path):
    path_set = set(path)
    rows = []

    for r in range(grid_size):
        row = []

        for c in range(grid_size):
            point = (r, c)

            if point == start:
                row.append("🟢 START")
            elif point == goal:
                row.append("🏁 GOAL")
            elif point in obstacles:
                row.append("⬛ BLOCK")
            elif point in path_set:
                row.append("🤖 PATH")
            else:
                row.append("⬜")

        rows.append(row)

    st.table(rows)


if st.button("Show Learned Robot Path"):

    path, reached_goal = get_path()

    st.subheader("Learned Robot Route")

    st.write(" → ".join(str(p) for p in path))

    if reached_goal:
        st.success(
            f"Destination reached in {len(path) - 1} moves!"
        )
    else:
        st.warning("Robot could not reach destination.")

    display_grid(path)
