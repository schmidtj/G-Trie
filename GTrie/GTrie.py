"""G-tries for induced subgraph matching on simple NetworkX graphs."""

import numbers
import pickle
import random
import sys
from operator import eq

import networkx as nx


def _equivalent(graph, fixed, left, right, states):
    """Can an automorphism map left to right while fixing the prefix?"""
    a = graph.copy()
    b = graph.copy()
    marker = object()
    for i, vertex in enumerate(fixed):
        a.nodes[vertex][marker] = b.nodes[vertex][marker] = i
    a.nodes[left][marker] = b.nodes[right][marker] = len(fixed)

    def equal_markers(x, y):
        return x.get(marker) == y.get(marker)

    return nx.is_isomorphic(
        a,
        b,
        node_match=eq if states else equal_markers,
        edge_match=eq if states else None,
    )


def _conditions(graph, states):
    # Each orbit's first vertex must have the lowest host rank.
    order = list(graph)
    return [
        (u, v)
        for i, u in enumerate(order)
        for v in order
        if v > u
        if _equivalent(graph, order[:i], u, v, states)
    ]


def _states_equal(left, right):
    """True when == holds, including NumPy scalar comparisons."""
    try:
        result = left == right
    except (TypeError, ValueError):
        return False
    if result is True or result is False:
        return result
    return (
        type(result).__name__ == "bool_"
        and getattr(result, "ndim", 1) == 0
        and bool(result)
    )


def _state_repr(value):
    """repr() after identifying attributes that compare equal with ==."""
    if isinstance(value, dict):
        items = sorted(
            (_state_repr(k), _state_repr(v)) for k, v in value.items()
        )
        return "dict" + repr(items)
    if isinstance(value, list):
        return repr([_state_repr(item) for item in value])
    if isinstance(value, tuple):
        return repr(tuple(_state_repr(item) for item in value))
    if isinstance(value, (set, frozenset)):
        items = sorted(_state_repr(item) for item in value)
        return "set" + repr(tuple(items))

    # True == 1 and False == 0, including values such as 1.0.
    if _states_equal(value, True):
        return repr(1)
    if _states_equal(value, False):
        return repr(0)

    if getattr(value, "ndim", 0) == 0:
        if isinstance(value, numbers.Complex) and not isinstance(
            value, numbers.Real
        ):
            if _states_equal(value.imag, 0):
                return _state_repr(value.real)
            return "complex" + repr(
                (_state_repr(value.real), _state_repr(value.imag))
            )

        try:
            integer = int(value)
        except (TypeError, ValueError, OverflowError):
            integer = None
        if integer is not None and _states_equal(value, integer):
            return repr(integer)

        try:
            ratio = value.as_integer_ratio()
        except (AttributeError, TypeError, ValueError, OverflowError):
            ratio = None
        if ratio is not None:
            return "frac" + repr(ratio)

        if _states_equal(value, float("inf")):
            return repr(float("inf"))
        if _states_equal(value, float("-inf")):
            return repr(float("-inf"))
    return repr(value)


def _canonical_order(graph, states):
    """Remove non-articulation vertices, resolving ties by graph structure."""
    original = dict(graph.degree)

    def signature(order):
        edges = tuple(graph.has_edge(u, v) for u in order for v in order)
        if not states:
            return edges

        def key(data):
            return sorted(
                (_state_repr(k), _state_repr(v)) for k, v in data.items()
            )

        return (
            edges,
            [key(graph.nodes[u]) for u in order],
            [
                key(graph[u][v])
                for u in order
                for v in order
                if graph.has_edge(u, v)
            ],
        )

    def visit(current, last, removed):
        if not current:
            return removed[::-1]
        degrees = dict(current.degree)
        cuts = set(nx.articulation_points(current.to_undirected()))
        scores = {
            u: (degrees[u], last[u], original[u])
            for u in current
            if u not in cuts
        }
        best = min(scores.values())
        choices = []
        for u, score in scores.items():
            if score != best or any(
                _equivalent(graph, removed, u, v, states) for v in choices
            ):
                continue
            choices.append(u)
        orders = []
        for u in choices:
            smaller = current.copy()
            smaller.remove_node(u)
            orders.append(visit(smaller, degrees, removed + [u]))
        return max(orders, key=signature)

    return visit(graph, original, [])


class GTrieNode:
    def __init__(self):
        self.depth = 0
        self.is_leaf = False
        self.label = None
        self.graph = nx.Graph()
        self.parent_sym_conditions = []
        self.final_sym_condition = []
        self.out_links = []
        self.in_links = []
        self.out_link_states = []
        self.in_link_states = []
        self.node_states = []
        self.children = []
        self.parent = None
        self.match_count = 0
        self.probability = 1.0

    def setDepth(self, depth):
        self.depth = depth

    def getDepth(self):
        return self.depth

    def setLeaf(self, isleaf):
        self.is_leaf = isleaf

    def isLeaf(self):
        return self.is_leaf

    def setLabel(self, label):
        self.label = label

    def getLabel(self):
        return self.label

    def setGraph(self, graph):
        self.graph = graph.copy()

    def getGraph(self, copy=False):
        if copy:
            return self.graph.copy()
        else:
            return self.graph

    def setOutLinks(self, links):
        self.out_links = links

    def getOutLinks(self):
        return self.out_links

    def setOutLinkStates(self, links):
        nodes = sorted(self.graph)
        self.out_link_states = [
            self.graph[nodes[-1]][v] if link else {}
            for v, link in zip(nodes, links)
        ]

    def getOutLinkStates(self):
        return self.out_link_states

    def setInLinks(self, links):
        self.in_links = links

    def getInLinks(self):
        return self.in_links

    def setInLinkStates(self, links):
        nodes = sorted(self.graph)
        self.in_link_states = [
            self.graph[v][nodes[-1]] if link else {}
            for v, link in zip(nodes, links)
        ]

    def getInLinkStates(self):
        return self.in_link_states

    def setNodeStates(self, states):
        self.node_states = states

    def getNodeStates(self):
        return self.node_states

    def setParentSymConditions(self, conditions):
        self.addParentSymConditions(conditions)
        parent = self.getParent()
        if parent is not None:
            while parent.getDepth() >= 1:
                new_conditions = []
                for condition in conditions:
                    if (
                        condition[0] in parent.getGraph().nodes()
                        and condition[1] in parent.getGraph().nodes()
                    ):
                        new_conditions.append(condition)
                parent.addParentSymConditions(new_conditions)
                parent = parent.getParent()

    def addParentSymConditions(self, conditions):
        self.parent_sym_conditions.append(conditions)

    def getParentSymConditions(self):
        return self.parent_sym_conditions

    def setFinalSymCondition(self, condition):
        self.final_sym_condition.append(condition)

    def getFinalSymCondition(self):
        return self.final_sym_condition

    def insertChild(self, child):
        child.depth = self.depth + 1
        self.children.append(child)

    def getChildren(self):
        return self.children

    def setParent(self, parent):
        self.parent = parent

    def getParent(self):
        return self.parent

    def getMatchCount(self):
        return self.match_count

    def incMatchCount(self):
        self.match_count += 1

    def clearMatchCount(self):
        self.match_count = 0

    def getProbability(self):
        return self.probability

    def setProbability(self, probability):
        self.probability = probability

    def areNodeStatesEqual(self, graph, k):
        return self.node_states[k] == graph.nodes[list(graph)[k]]

    def areEdgeStatesEqual(self, graph, k):
        return all(
            graph.get_edge_data(u, v) == data
            for u, v, data in self.graph.edges(data=True)
            if u <= k and v <= k
        )

    @staticmethod
    def _respects(vertices, conditions):
        # Canonical vertices are numbered from one.
        return all(
            vertices[u - 1] < vertices[v - 1]
            for u, v in conditions
            if max(u, v) <= len(vertices)
        )

    def areConditionsRespectedWeak(self, vertices):
        return not self.parent_sym_conditions or any(
            self._respects(vertices, c) for c in self.parent_sym_conditions
        )

    def areConditionsRespectedStrict(self, vertices, candidate):
        return all(
            self._respects(vertices + [candidate], c)
            for c in self.final_sym_condition
        )

    def getMinLabelForCurrentPos(self, v_used):
        return min(
            (
                max(
                    (
                        v_used[u - 1] + 1
                        for u, v in group
                        if v == len(v_used) + 1
                    ),
                    default=0,
                )
                for group in self.parent_sym_conditions
            ),
            default=0,
        )


class GTrie:
    """Store patterns and enumerate their induced occurrences."""

    def __init__(self, include_null_graph=True):
        """Constructor"""
        self.root = GTrieNode()
        self.null_graph = include_null_graph
        self.matches = []
        self.dict_matches = {}
        self.max_matches = sys.maxsize

    def getMatches(self, labels=False):
        if labels:
            return self.dict_matches
        else:
            return self.matches

    def clearMatchCount(self, node):
        if node.isLeaf():
            node.clearMatchCount()

        for child in node.getChildren():
            self.clearMatchCount(child)

    def setMaxMatches(self, maximum):
        self.max_matches = maximum

    def setProbability(self, node, probability):
        if not probability:
            node.setProbability(1)
        else:
            node.setProbability(probability[node.getDepth()])
        for child in node.getChildren():
            self.setProbability(child, probability)

    def updateProbabilities(self, node):
        parent = node.getParent()
        if parent is not None:
            updateParent = True

            for child in parent.getChildren():
                if child.getMatchCount() < self.max_matches:
                    updateParent = False
                    break

            if updateParent:
                parent.setProbability(0.0)
                self.updateProbabilities(parent)

    def get_subgraphs(self, node=None, subgraphs=None):
        if node is None:
            node = self.root
        if subgraphs is None:
            subgraphs = []
        if node.isLeaf():
            subgraphs.append(node.getGraph(copy=True))
        for child in node.children:
            self.get_subgraphs(child, subgraphs)
        return subgraphs

    def read(self, path):
        """Load a trie from a trusted pickle."""
        with open(path, "rb") as stream:
            self.root = pickle.load(stream)

    def write(self, path):
        with open(path, "wb") as stream:
            pickle.dump(self.root, stream)

    def GTCannon(self, Graph, states=False):
        if Graph.is_multigraph():
            raise nx.NetworkXNotImplemented("Parallel edges are unsupported")
        order = _canonical_order(Graph, states)
        ids = {u: i for i, u in enumerate(order, 1)}
        result = Graph.__class__()
        result.graph.update(Graph.graph)
        result.add_nodes_from((ids[u], Graph.nodes[u]) for u in order)
        result.add_edges_from(
            (ids[u], ids[v], data) for u, v, data in Graph.edges(data=True)
        )
        return result

    def GTrieInsert(self, graph, label=None, states=False):
        graph = self.GTCannon(graph, states)
        if self.null_graph and not self.root.isLeaf():
            self.root.setLeaf(True)
            self.root.setLabel(label)
        node = self.root
        for k, v in enumerate(graph):
            prefix = range(1, v + 1)
            row = [graph.has_edge(v, u) for u in prefix]
            column = [graph.has_edge(u, v) for u in prefix]
            for child in node.children:
                if child.out_links != row or child.in_links != column:
                    continue
                if child.graph.is_directed() != graph.is_directed():
                    continue
                if states and not (
                    child.areNodeStatesEqual(graph, k)
                    and child.areEdgeStatesEqual(graph, k + 1)
                ):
                    continue
                break
            else:
                child = GTrieNode()
                child.setGraph(graph.subgraph(prefix))
                child.setInLinks(column)
                child.setOutLinks(row)
                child.setNodeStates([graph.nodes[u] for u in prefix])
                child.setInLinkStates(column)
                child.setOutLinkStates(row)
                node.insertChild(child)
                child.setParent(node)
            node = child
        node.setLeaf(True)
        conditions = _conditions(graph, states)
        if conditions not in node.final_sym_condition:
            node.setFinalSymCondition(conditions)
            node.setParentSymConditions(conditions)
        if label is not None:
            node.setLabel(label)

    def GTrieMatch(self, graph, probability=None, labels=False, states=False):
        if graph.is_multigraph():
            raise nx.NetworkXNotImplemented("Parallel edges are unsupported")
        self.clearMatch()
        self.setProbability(self.root, probability)
        self.add_null_match(graph, self.root, labels)
        ranks = {v: i for i, v in enumerate(graph)}
        for child in self.root.children:
            if random.random() < child.probability:
                self.match(graph, child, [], labels, states, ranks)

    def add_null_match(self, graph, trie_node, labels):
        if trie_node.isLeaf() and self.null_graph:
            self.foundMatch(trie_node, graph, [], labels)

    def match(self, graph, trie_node, nodes_used, labels, states, ranks=None):
        if ranks is None:
            ranks = {v: i for i, v in enumerate(graph)}
        vertices = self.matchingVertices(
            graph, trie_node, nodes_used, states, ranks
        )
        random.shuffle(vertices)
        used = [ranks[u] for u in nodes_used]
        for v in vertices:
            path = nodes_used + [v]
            if trie_node.isLeaf() and trie_node.areConditionsRespectedStrict(
                used, ranks[v]
            ):
                self.foundMatch(trie_node, graph, path, labels)
            for child in trie_node.children:
                if random.random() < child.probability:
                    self.match(graph, child, path, labels, states, ranks)

    @staticmethod
    def _candidates(graph, node, used):
        # Ribeiro & Silva (2014), section 3.4.1. Each required
        # direction independently bounds the set of candidates.
        neighborhoods = []
        for i, u in enumerate(used):
            if node.in_links[i]:
                neighborhoods.append(graph.adj[u])
            if node.out_links[i]:
                neighborhoods.append(
                    graph.pred[u] if graph.is_directed() else graph.adj[u]
                )
        # The first vertex of each disconnected component is unconstrained.
        return min(neighborhoods, key=len, default=graph)

    def matchingVertices(
        self, graph, trie_node, nodes_used, states, ranks=None
    ):
        if graph.is_directed() != trie_node.graph.is_directed():
            return []
        if ranks is None:
            ranks = {v: i for i, v in enumerate(graph)}
        used = [ranks[u] for u in nodes_used]
        vertices = []
        for v in self._candidates(graph, trie_node, nodes_used):
            if v in nodes_used or not trie_node.areConditionsRespectedWeak(
                used + [ranks[v]]
            ):
                continue
            if states and graph.nodes[v] != trie_node.node_states[-1]:
                continue
            for i, u in enumerate(nodes_used + [v]):
                incoming = graph.get_edge_data(u, v)
                outgoing = graph.get_edge_data(v, u)
                if (incoming is not None) != trie_node.in_links[i]:
                    break
                if (outgoing is not None) != trie_node.out_links[i]:
                    break
                if states and (
                    incoming is not None
                    and incoming != trie_node.in_link_states[i]
                    or outgoing is not None
                    and outgoing != trie_node.out_link_states[i]
                ):
                    break
            else:
                vertices.append(v)
        return vertices

    def foundMatch(self, node, graph, match, labels):
        if node.match_count >= self.max_matches:
            return
        node.incMatchCount()
        target = (
            self.dict_matches.setdefault(node.label, [])
            if labels
            else self.matches
        )
        target.append(graph.subgraph(match).copy())

    def clearMatch(self):
        self.matches = []
        self.dict_matches = {}
        self.clearMatchCount(self.root)

    def createGTrieWithFour(self):
        four_1 = nx.Graph()
        four_2 = nx.Graph()
        four_3 = nx.Graph()
        four_4 = nx.Graph()
        four_5 = nx.Graph()
        four_6 = nx.Graph()
        three_1 = nx.Graph()
        three_2 = nx.Graph()
        four_1.add_nodes_from([1, 2, 3, 4])
        four_2.add_nodes_from([1, 2, 3, 4])
        four_3.add_nodes_from([1, 2, 3, 4])
        four_4.add_nodes_from([1, 2, 3, 4])
        four_5.add_nodes_from([1, 2, 3, 4])
        four_6.add_nodes_from([1, 2, 3, 4])
        three_1.add_nodes_from([1, 2, 3])
        three_2.add_nodes_from([1, 2, 3])
        four_1.add_edges_from([(1, 4), (2, 4), (3, 4)])
        four_2.add_edges_from([(1, 3), (1, 4), (2, 4)])
        four_3.add_edges_from([(1, 3), (1, 4), (2, 4), (3, 4)])
        four_4.add_edges_from([(1, 3), (1, 4), (2, 3), (2, 4)])
        four_5.add_edges_from([(1, 3), (1, 4), (2, 3), (2, 4), (3, 4)])
        four_6.add_edges_from(
            [
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
                (3, 4),
            ]
        )
        three_1.add_edges_from([(1, 2), (2, 3), (1, 3)])
        three_2.add_edges_from([(1, 2), (2, 3)])
        self.GTrieInsert(four_1)
        self.GTrieInsert(four_2)
        self.GTrieInsert(four_3)
        self.GTrieInsert(four_4)
        self.GTrieInsert(four_5)
        self.GTrieInsert(four_6)
        self.GTrieInsert(three_1)
        self.GTrieInsert(three_2)

    def insertEdgeStateTest(self, correct=False):
        four_1 = nx.Graph()
        four_2 = nx.Graph()
        four_3 = nx.Graph()
        four_4 = nx.Graph()
        three_1 = nx.Graph()

        four_1.add_nodes_from([1, 2, 3, 4])
        four_2.add_nodes_from([1, 2, 3, 4])
        four_3.add_nodes_from([1, 2, 3, 4])
        four_4.add_nodes_from([1, 2, 3, 4])
        three_1.add_nodes_from([1, 2, 3])

        four_1.add_edge(1, 2, state=2)
        four_1.add_edge(2, 3, state=1)
        four_1.add_edge(1, 3, state=1)
        four_1.add_edge(1, 4, state=1)

        four_2.add_edge(1, 2, state=2)
        four_2.add_edge(2, 3, state=1)
        four_2.add_edge(1, 3, state=1)
        four_2.add_edge(1, 4, state=1)
        four_2.add_edge(3, 4, state=2)

        four_3.add_edge(1, 2, state=1)
        four_3.add_edge(2, 3, state=1)
        four_3.add_edge(3, 4, state=1)
        four_3.add_edge(1, 4, state=1)

        four_4.add_edge(1, 2, state=1)
        four_4.add_edge(1, 3, state=2)
        four_4.add_edge(1, 4, state=1)

        three_1.add_edge(1, 2, state=2)
        three_1.add_edge(2, 3, state=1)
        three_1.add_edge(1, 3, state=1)

        if correct:
            self.GTrieInsert(three_1, states=True)
            self.GTrieInsert(four_1, states=True)
            self.GTrieInsert(four_2, states=True)
            self.GTrieInsert(four_3, states=True)
            self.GTrieInsert(four_4, states=True)
        else:
            self.GTrieInsert(four_1, states=True)
            self.GTrieInsert(four_2, states=True)
            self.GTrieInsert(four_3, states=True)
            self.GTrieInsert(four_4, states=True)
            self.GTrieInsert(three_1, states=True)

    def unconnectedNodeTest(self):
        three_1 = nx.Graph()
        three_2 = nx.Graph()
        three_3 = nx.Graph()
        four_1 = nx.Graph()

        three_1.add_nodes_from([1, 2, 3])
        three_2.add_nodes_from([1, 2, 3])
        three_3.add_nodes_from([1, 2, 3])
        four_1.add_nodes_from([1, 2, 3, 4])

        three_1.add_edges_from([(1, 2)])
        three_3.add_edges_from([(1, 2), (2, 3), (1, 3)])
        four_1.add_edges_from([(1, 2), (2, 3), (1, 3)])

        self.GTrieInsert(three_1)
        self.GTrieInsert(three_2)
        self.GTrieInsert(three_3)
        self.GTrieInsert(four_1)

    def realDataTest(self):
        for i, graph in enumerate(
            nx.readwrite.graphml.GraphMLReader()(path="insert_Graphs.graphML")
        ):
            self.GTrieInsert(graph, i, states=True)

    def insert_from_network_frames(self, path):
        reader = nx.readwrite.graphml.GraphMLReader()
        for i, graph in enumerate(reader(path=path)):
            self.GTrieInsert(graph, i)

    def empty_graph_test(self):
        self.GTrieInsert(nx.Graph())
        self.GTrieMatch(nx.Graph())
        print(self.matches)
