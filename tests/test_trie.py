from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import networkx as nx

from GTrie.GTrie import GTrie, GTrieNode


class TrieTests(TestCase):
    def test_induced_census(self):
        patterns = [g for g in nx.graph_atlas_g() if 0 < len(g) <= 4]
        trie = GTrie(False)
        for i, g in enumerate(patterns):
            trie.GTrieInsert(g, i)
        for host in nx.graph_atlas_g():
            if len(host) != 5:
                continue
            trie.GTrieMatch(host, labels=True)
            matches = trie.getMatches(True)
            for i, g in enumerate(patterns):
                expected = [
                    frozenset(v)
                    for v in combinations(host, len(g))
                    if nx.is_isomorphic(host.subgraph(v), g)
                ]
                self.assertCountEqual(
                    [frozenset(m) for m in matches.get(i, [])], expected
                )

    def test_smallest_required_neighborhood(self):
        graph = nx.star_graph(5)
        node = GTrieNode()
        node.in_links = node.out_links = [1, 1, 0, 0]
        graph.add_node(6)
        self.assertEqual(set(GTrie._candidates(graph, node, [0, 1, 6])), {0})

    def test_directed(self):
        host = nx.DiGraph([(1, 2), (3, 2), (2, 1), (3, 4)])
        trie = GTrie(False)
        trie.GTrieInsert(nx.DiGraph([(0, 1)]))
        trie.GTrieMatch(host)
        self.assertCountEqual(
            [list(g.edges) for g in trie.matches], [[(3, 2)], [(3, 4)]]
        )

    def test_states(self):
        pattern = nx.Graph()
        pattern.add_edge(0, 1, weight=0)
        pattern.nodes[0]["color"] = "red"
        host = nx.Graph()
        host.add_edge("b", -1, weight=0)
        host.add_edge("c", -1, weight=1)
        host.nodes[-1]["color"] = "red"
        trie = GTrie(False)
        trie.GTrieInsert(pattern, states=True)
        trie.GTrieMatch(host, states=True)
        self.assertEqual([set(m) for m in trie.matches], [{"b", -1}])

    def test_canonical_order(self):
        trie = GTrie(False)
        trie.GTrieInsert(nx.path_graph(4))
        trie.GTrieInsert(nx.Graph([(8, 9), (7, 8), (9, 6)]))
        self.assertEqual(len(trie.get_subgraphs()), 1)
        self.assertEqual(len(trie.get_subgraphs()), 1)

    def test_round_trip(self):
        trie = GTrie()
        trie.GTrieInsert(nx.path_graph(2))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trie"
            trie.write(path)
            trie = GTrie()
            trie.read(path)
        trie.setMaxMatches(1)
        for _ in range(2):
            trie.GTrieMatch(nx.complete_graph(4))
            self.assertCountEqual(list(map(len, trie.matches)), [0, 2])
