from tools.modules import *
from tools.filter import filter
import time
import heapq
import tools.gen_worker as gen_worker


def validate_waypoints(waypoints, source):
    if not isinstance(waypoints, (list, tuple)):
        raise TypeError(f"{source} must return a list of [x, y] points; got {waypoints!r}")

    for index, point in enumerate(waypoints):
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or not all(isinstance(value, (int, float)) for value in point)):
            raise ValueError(
                f"{source} returned malformed waypoint at index {index}: "
                f"{point!r}; full value={waypoints!r}"
            )


def _child_id(parent_id, k):
    return 2 * parent_id + 1 + k


class Task:
    def __init__(self, env):
        self.env = env
        self.goal = env["Goal Point"]
        self.start = env["Start Point"]
        self.total = 0
        self.t = 0

    def _build_tree_nodes(self, children_by_parent):
   
        initial_path = [list(self.env["Start Point"])]
        nodes = {0: [initial_path, "We should start from the Start Point."]}

        max_parent = max(children_by_parent.keys()) if children_by_parent else -1
        for parent_id in range(max_parent + 1):
            if parent_id not in nodes:
                continue  
            parent_state = nodes[parent_id]
            candidates = children_by_parent.get(parent_id, [])[:2]
            for k, candidate in enumerate(candidates):
                child_id = _child_id(parent_id, k)
                if child_id in nodes:
                    continue
                temp_state = parent_state.copy()
                temp_path = parent_state[-2].copy()
                temp_path.append(candidate["Point"])
                temp_state.append(temp_path)
                temp_state.append(candidate.get("Thought", ""))
                nodes[child_id] = temp_state
        return nodes

    def operate(self):
        children_by_parent, elapsed, _, _ = gen_worker.generate_tree(
            self.env, self.start, self.goal
        )
        self.t += elapsed
        nodes = self._build_tree_nodes(children_by_parent)


        state_ids = [0]
        for depth in range(3):
            return_ids = []
            expand_ids = []
            for nid in state_ids:
                if self.goal == nodes[nid][-2][-1]:
                    return_ids.append(nid) 
                else:
                    expand_ids.append(nid)

            layer_ids = []
            for pid in expand_ids:
                for k in range(2):
                    cid = _child_id(pid, k)
                    if cid in nodes:  
                        layer_ids.append(cid)

            if layer_ids:
                layer_states = [nodes[cid] for cid in layer_ids]
                start = time.time()
                scores = batch_value(layer_states, self.goal, self.env)
                self.t += time.time() - start

                temp_ids, score_data = [], []
                for cid, score in zip(layer_ids, scores):
                    if score == -1:
                        print("Score Error.")
                        exit(1)
                    elif score == -2:
                        continue
                    elif not is_valid_waypoint(nodes[cid][-2][-1], self.start, self.goal, self.env):
                        continue  # out of bounds / on barrier / behind start or past goal / farther from goal than start
                    temp_ids.append(cid)
                    score_data.append(score)

                if not temp_ids:
                   
                    continue

                top3 = heapq.nlargest(
                    3, [(i, v) for i, v in enumerate(score_data)], lambda x: x[1]
                )
                state_ids = return_ids + [temp_ids[i] for i, _ in top3]
            else:
                if return_ids:
                    state_ids = return_ids

        state_list = [nodes[nid] for nid in state_ids]

        temp = final_evaluate(state_list, self.goal, self.env)
        validate_waypoints(temp, "final_evaluate")

        s_waypoints = [self.start] + temp if self.start not in temp else temp
        full_waypoints = s_waypoints + [self.goal] if self.goal not in s_waypoints else s_waypoints

        GeneratedPath = filter(self.env, full_waypoints, self.goal)

        return GeneratedPath, self.t
