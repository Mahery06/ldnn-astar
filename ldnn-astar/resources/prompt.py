general_prompt = """
Background: {type_in}

Node selection method:
{data}

Current state:
{state}

Task:
Generate exactly 2 candidate next nodes based on Current state.

Selection constraints:
1. Select nodes close to obstacles rather than deliberately keeping away from them.
2. Obstacles are not mandatory barriers. Passing through gaps is allowed when the gaps are traversable.
3. Each candidate must satisfy the following condition with EVERY existing path point:
   abs(x - px) >= 2 OR abs(y - py) >= 2.
   Do not select adjacent or nearby grids that violate this condition.

Output requirements:
Return exactly 2 candidates as a valid JSON array.
Each candidate must contain only:
- "Point": [x, y]

Required format:
[
  {{"Point": [x, y]}},
  {{"Point": [x, y]}}
]

Output JSON only. Do not include Markdown or additional text.
"""


tree_prompt = """
Background: {type_in}

Node selection method:
{data}

Start node:
- Node 0: current path = {root_path}, current node = {start_point}, goal = {goal_point}

Task:
Expand the start node into a COMPLETE binary tree of 3 expansion levels in ONE response.
Node ids are assigned in breadth-first order:
- Level 1: Node 0 has exactly 2 children: Node 1, Node 2.
- Level 2: Node 1 has exactly 2 children: Node 3, Node 4; Node 2 has exactly 2 children: Node 5, Node 6.
- Level 3: Node 3 -> Node 7, Node 8; Node 4 -> Node 9, Node 10; Node 5 -> Node 11, Node 12; Node 6 -> Node 13, Node 14.
Total: 14 new candidate nodes.
Each node's Point is appended to its parent's path. Its path consists of all ancestor points from the root Node 0 to the parent, followed by its own Point.

Selection constraints (apply to each candidate against EVERY point on its own parent-chain path):
1. Select nodes close to obstacles rather than deliberately keeping away from them.
2. Obstacles are not mandatory barriers. Passing through gaps is allowed when the gaps are traversable.
3. Each candidate must satisfy the following condition with EVERY existing path point of its parent chain:
   abs(x - px) >= 2 OR abs(y - py) >= 2.
   Do not select adjacent or nearby grids that violate this condition.
4. Each expanded node must have exactly 2 distinct children.
5. Map bounds: every candidate must satisfy 0 <= x <= 50 and 0 <= y <= 30, and must not lie on a barrier cell.
6. Direction: every candidate must lie between the start and the goal along the start->goal direction (do not go behind the start or past the goal), and must be no farther from the goal than the start.

Output requirements:
Return a single valid JSON array of 14 objects, in breadth-first order
(parents: 0,0,1,1,2,2,3,3,4,4,5,5,6,6).
Each object must contain only:
- "Parent": integer id of the parent node
- "Point": [x, y]

Required format:
[
  {{"Parent": 0, "Point": [x, y]}},
  {{"Parent": 0, "Point": [x, y]}},
  {{"Parent": 1, "Point": [x, y]}},
  {{"Parent": 1, "Point": [x, y]}},
  {{"Parent": 2, "Point": [x, y]}},
  {{"Parent": 2, "Point": [x, y]}},
  {{"Parent": 3, "Point": [x, y]}},
  {{"Parent": 3, "Point": [x, y]}},
  {{"Parent": 4, "Point": [x, y]}},
  {{"Parent": 4, "Point": [x, y]}},
  {{"Parent": 5, "Point": [x, y]}},
  {{"Parent": 5, "Point": [x, y]}},
  {{"Parent": 6, "Point": [x, y]}},
  {{"Parent": 6, "Point": [x, y]}}
]

Output JSON only. Do not include Markdown or additional text.
"""
