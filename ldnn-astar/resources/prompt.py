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
Expand the start node into a COMPLETE binary tree of 4 expansion levels in ONE response.
Node ids are assigned in breadth-first order:
- Level 1: Node 0 has exactly 2 children: Node 1, Node 2.
- Level 2: Node 1 has exactly 2 children: Node 3, Node 4; Node 2 has exactly 2 children: Node 5, Node 6.
- Level 3: Node 3 -> Node 7, Node 8; Node 4 -> Node 9, Node 10; Node 5 -> Node 11, Node 12; Node 6 -> Node 13, Node 14.
- Level 4: Node 7 -> Node 15, Node 16; Node 8 -> Node 17, Node 18; Node 9 -> Node 19, Node 20; Node 10 -> Node 21, Node 22; Node 11 -> Node 23, Node 24; Node 12 -> Node 25, Node 26; Node 13 -> Node 27, Node 28; Node 14 -> Node 29, Node 30.
Total: 30 new candidate nodes.
Each node's Point is appended to its parent's path. Its path consists of all ancestor points from the root Node 0 to the parent, followed by its own Point.

Selection constraints (apply to each candidate against EVERY point on its own parent-chain path):
1. Select nodes close to obstacles rather than deliberately keeping away from them.
2. Obstacles are not mandatory barriers. Passing through gaps is allowed when the gaps are traversable.
3. Each candidate must satisfy the following condition with EVERY existing path point of its parent chain:
   abs(x - px) >= 2 OR abs(y - py) >= 2.
   Do not select adjacent or nearby grids that violate this condition.
4. Each expanded node must have exactly 2 distinct children.

Output requirements:
Return a single valid JSON array of 30 objects, in breadth-first order
(parents: 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14).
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
  {{"Parent": 6, "Point": [x, y]}},
  {{"Parent": 7, "Point": [x, y]}},
  {{"Parent": 7, "Point": [x, y]}},
  {{"Parent": 8, "Point": [x, y]}},
  {{"Parent": 8, "Point": [x, y]}},
  {{"Parent": 9, "Point": [x, y]}},
  {{"Parent": 9, "Point": [x, y]}},
  {{"Parent": 10, "Point": [x, y]}},
  {{"Parent": 10, "Point": [x, y]}},
  {{"Parent": 11, "Point": [x, y]}},
  {{"Parent": 11, "Point": [x, y]}},
  {{"Parent": 12, "Point": [x, y]}},
  {{"Parent": 12, "Point": [x, y]}},
  {{"Parent": 13, "Point": [x, y]}},
  {{"Parent": 13, "Point": [x, y]}},
  {{"Parent": 14, "Point": [x, y]}},
  {{"Parent": 14, "Point": [x, y]}}
]

Output JSON only. Do not include Markdown or additional text.
"""
