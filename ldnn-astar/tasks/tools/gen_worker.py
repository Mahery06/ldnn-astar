import os
import re
import json
import time

import numpy as np

from model.initial import deepseek
from resources.prompt import tree_prompt
from resources.data_1500 import standard_prompt

data = standard_prompt

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result", "ablation.txt")


class CandidateParseError(RuntimeError):
    """模型输出无法解析出候选节点时抛出。"""


def build_tree_prompt(env: dict, start_point: list, goal_point: list) -> str:
    return tree_prompt.format(
        type_in=env,
        data=data,
        root_path=[start_point],
        start_point=start_point,
        goal_point=goal_point,
    )


def _to_point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        return [int(round(float(value[0]))), int(round(float(value[1])))]
    except (TypeError, ValueError):
        return None


def _get_parent(item):
    for key in ("Parent", "parent", "State", "state", "Index", "index"):
        if key in item and item[key] is not None:
            try:
                return int(item[key])
            except (TypeError, ValueError):
                return None
    return None


def _get_point(item):
    for key in ("Point", "point", "node", "Node", "Next", "next"):
        if key in item:
            return _to_point(item[key])
    return None


def _add_child(children, parent, point, thought=""):
    if point is None or parent is None:
        return
    children.setdefault(parent, [])
    if len(children[parent]) >= 2:
        return
    children[parent].append({"Point": point, "Thought": str(thought or "")})


def parse_tree_candidates(raw: str) -> dict:
   
    children = {}
    text = (raw or "").strip()
    if not text:
        raise CandidateParseError("模型输出为空")

    text_clean = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip()

    parsed = None
    try:
        parsed = json.loads(text_clean)
    except (json.JSONDecodeError, ValueError):
        m = re.search(r"[\[{].*[\]}]", text_clean, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group())
            except (json.JSONDecodeError, ValueError):
                parsed = None

    if isinstance(parsed, dict):
        if "candidates" in parsed:
            parsed = parsed["candidates"]
        elif all(str(k).isdigit() for k in parsed.keys()):
            for k, v in parsed.items():
                parent = int(k)
                if isinstance(v, dict):
                    v = [v]
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            pt = _get_point(item)
                            if pt is not None:
                                _add_child(children, parent, pt, item.get("Thought", ""))
                        elif isinstance(item, (list, tuple)):
                            pt = _to_point(item)
                            if pt is not None:
                                _add_child(children, parent, pt)

    if isinstance(parsed, list):
        flat = False

        for item in parsed:
            if not isinstance(item, dict):
                continue
            pt = _get_point(item)
            if pt is None:
                continue
            parent = _get_parent(item)
            if parent is not None:
                flat = True
                _add_child(children, parent, pt, item.get("Thought", ""))
        # 1b) 若既没有 Parent 字段，则先收集坐标，按 BFS 顺序每 2 个归一个父节点
        if not flat:
            points = []
            for item in parsed:
                if isinstance(item, dict):
                    pt = _get_point(item)
                    if pt is not None:
                        points.append((pt, item.get("Thought", "")))
                elif isinstance(item, (list, tuple)):
                    pt = _to_point(item)
                    if pt is not None:
                        points.append((pt, ""))
            assign_bfs_children(children, points)


    if not children:
        point_re = re.compile(
            r'"Point"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
        )
        points = [
            ([int(round(float(m.group(1)))), int(round(float(m.group(2))))], "")
            for m in point_re.finditer(text_clean)
        ]
        if points:
            assign_bfs_children(children, points)

    if not children:
        raise CandidateParseError(
            "无法从模型输出中解析出候选节点，原文前 300 字符：\n" + text[:300]
        )
    return children


def assign_bfs_children(children: dict, points: list):

    for i, (pt, thought) in enumerate(points[:14]):
        parent = i // 2
        _add_child(children, parent, pt, thought)


def generate_tree(env: dict, start_point: list, goal_point: list):

    prompt = build_tree_prompt(env, start_point, goal_point)
    t0 = time.perf_counter()
    raw = deepseek(prompt)
    elapsed = time.perf_counter() - t0
    try:
        children = parse_tree_candidates(raw)
    except CandidateParseError:
        with open(RESULT_PATH, "a", encoding="utf-8") as f:
            print(f"{env['Start Point']}  \"Goal Point\": {env['Goal Point']}        NA", file=f)
        raise
    return children, elapsed, prompt, raw
