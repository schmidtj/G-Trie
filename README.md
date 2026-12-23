# G-Trie

Find induced subgraphs in simple NetworkX graphs and digraphs. The package
works independently of PyGNA. Use Python 3.12+ and NetworkX 3.7 or later
in the 3.x series. Install from this directory with `python -m pip install .`.
The old Windows executables in dist predate this version.

```python
import networkx as nx
from GTrie.GTrie import GTrie

trie = GTrie(include_null_graph=False)
trie.GTrieInsert(nx.path_graph(3), label="path")
trie.GTrieMatch(nx.cycle_graph(4), labels=True)
assert len(trie.getMatches(labels=True)["path"]) == 4
```

By default, the trie also reports the empty graph once. Set states=True
on both insertion and matching to compare node and edge attributes exactly.
Use one state mode per trie. Use a host with the same directedness as the
pattern. Canonicalization can be expensive for large patterns.
Only read trusted pickle files. Rebuild older tries from their source graphs.

The matching algorithm follows [Ribeiro and Silva, section 3.4](https://www.dcc.fc.up.pt/~pribeiro/pubs/pdf/ribeiro-dmkd2014.pdf).
For each extension, it checks unused vertices from the smallest required
neighborhood against all required edges and nonedges. With no required
neighbor, all unused vertices are eligible.

## Tests

```sh
python -m pip install ".[test]"
python -m nose2
pycodestyle GTrie tests setup.py
```
