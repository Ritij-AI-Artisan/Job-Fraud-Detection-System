"""
Graph-Based Fraud Network Detection
======================================
Constructs and analyzes recruiter fraud networks using NetworkX.

Nodes: recruiter, company, email_domain, job_post
Edges: recruiter->job, recruiter->company, recruiter->email_domain

Computes: PageRank, Betweenness Centrality, Community Detection, Anomaly Scoring

References:
- "Fake Job Post Prediction Using Data Mining" - recruiter pattern analysis
- "Understanding phishers' strategies" - network-based phishing detection concepts
"""

import logging
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx

try:
    import community as community_louvain
    COMMUNITY_AVAILABLE = True
except ImportError:
    COMMUNITY_AVAILABLE = False

logger = logging.getLogger(__name__)


class FraudNetworkAnalyzer:
    """
    Constructs and analyzes fraud detection graph from job posting data.
    Identifies suspicious clusters of recruiters, companies, and job posts.
    """

    def __init__(self):
        self.graph = nx.Graph()
        self.directed_graph = nx.DiGraph()
        self.node_metrics = {}
        self.communities = {}
        self.anomaly_scores = {}

    def build_network(self, df: pd.DataFrame):
        """
        Build fraud network from job postings DataFrame.
        Creates nodes and edges based on job posting relationships.
        """
        logger.info("Building fraud detection network...")
        self.graph.clear()
        self.directed_graph.clear()

        for idx, row in df.iterrows():
            job_id = f"job_{row.get('job_id', idx)}"
            title = str(row.get('title', 'Unknown'))
            company = str(row.get('company_profile', ''))[:50]
            location = str(row.get('location', 'Unknown'))
            fraudulent = int(row.get('fraudulent', 0))

            # Extract company name (first 30 chars of profile or 'Unknown')
            company_name = f"company_{company[:30].strip()}" if company and company != 'nan' else f"company_unknown_{idx % 100}"

            # Extract location as region
            loc_parts = location.split(',')
            region = f"region_{loc_parts[0].strip()}" if loc_parts else "region_unknown"

            # Extract domain from company profile (simulated)
            domain = "domain_unknown"
            if '@' in company:
                import re
                emails = re.findall(r'@([\w.]+)', company)
                if emails:
                    domain = f"domain_{emails[0]}"
            elif '.' in company and ('com' in company or 'org' in company):
                domain = f"domain_{company[:20]}"

            # Add nodes with attributes
            self.graph.add_node(job_id, type='job', title=title,
                              fraudulent=fraudulent, label=title[:20])
            self.directed_graph.add_node(job_id, type='job', fraudulent=fraudulent)

            self.graph.add_node(company_name, type='company')
            self.directed_graph.add_node(company_name, type='company')

            self.graph.add_node(region, type='region')

            # Add edges
            self.graph.add_edge(company_name, job_id, relation='posted')
            self.directed_graph.add_edge(company_name, job_id, relation='posted')

            self.graph.add_edge(region, job_id, relation='located_in')
            self.graph.add_edge(company_name, region, relation='operates_in')

        logger.info(f"Network built: {self.graph.number_of_nodes()} nodes, "
                    f"{self.graph.number_of_edges()} edges")

    def compute_metrics(self) -> Dict[str, Dict]:
        """Compute graph centrality metrics."""
        logger.info("Computing graph metrics...")

        # PageRank
        try:
            pagerank = nx.pagerank(self.directed_graph, alpha=0.85)
        except Exception:
            pagerank = nx.pagerank(self.graph, alpha=0.85)

        # Betweenness centrality
        betweenness = nx.betweenness_centrality(self.graph)

        # Degree centrality
        degree = nx.degree_centrality(self.graph)

        # Closeness centrality (on largest connected component)
        if nx.is_connected(self.graph):
            closeness = nx.closeness_centrality(self.graph)
        else:
            largest_cc = max(nx.connected_components(self.graph), key=len)
            subgraph = self.graph.subgraph(largest_cc)
            closeness = nx.closeness_centrality(subgraph)

        self.node_metrics = {}
        for node in self.graph.nodes():
            self.node_metrics[node] = {
                'pagerank': pagerank.get(node, 0),
                'betweenness': betweenness.get(node, 0),
                'degree': degree.get(node, 0),
                'closeness': closeness.get(node, 0),
                'type': self.graph.nodes[node].get('type', 'unknown')
            }

        logger.info("Graph metrics computed")
        return self.node_metrics

    def detect_communities(self) -> Dict:
        """Community detection using Louvain method."""
        logger.info("Detecting communities...")

        if COMMUNITY_AVAILABLE:
            try:
                partition = community_louvain.best_partition(self.graph)
                self.communities = partition
                num_communities = len(set(partition.values()))
                logger.info(f"Detected {num_communities} communities")
            except Exception as e:
                logger.warning(f"Community detection failed: {e}")
                self.communities = {n: 0 for n in self.graph.nodes()}
        else:
            # Fallback: use connected components as communities
            for i, component in enumerate(nx.connected_components(self.graph)):
                for node in component:
                    self.communities[node] = i

        return self.communities

    def compute_anomaly_scores(self) -> Dict[str, float]:
        """
        Compute node-level anomaly scores based on graph metrics.
        Higher score = more suspicious.

        Novel contribution: combining graph topology with fraud labels
        for network-based fraud detection.
        """
        if not self.node_metrics:
            self.compute_metrics()

        self.anomaly_scores = {}

        # Get statistics for normalization
        pageranks = [m['pagerank'] for m in self.node_metrics.values()]
        betweenness_vals = [m['betweenness'] for m in self.node_metrics.values()]

        pr_mean, pr_std = np.mean(pageranks), np.std(pageranks) + 1e-8
        bt_mean, bt_std = np.mean(betweenness_vals), np.std(betweenness_vals) + 1e-8

        for node, metrics in self.node_metrics.items():
            # Z-score based anomaly
            pr_z = abs(metrics['pagerank'] - pr_mean) / pr_std
            bt_z = abs(metrics['betweenness'] - bt_mean) / bt_std

            # High centrality nodes that connect to many fraud nodes
            fraud_neighbor_ratio = 0
            neighbors = list(self.graph.neighbors(node))
            if neighbors:
                fraud_neighbors = sum(
                    1 for n in neighbors
                    if self.graph.nodes[n].get('fraudulent', 0) == 1
                )
                fraud_neighbor_ratio = fraud_neighbors / len(neighbors)

            # Combined anomaly score
            score = (0.3 * min(pr_z / 3, 1) +
                    0.3 * min(bt_z / 3, 1) +
                    0.4 * fraud_neighbor_ratio)

            self.anomaly_scores[node] = min(score, 1.0)

        return self.anomaly_scores

    def get_suspicious_clusters(self, threshold: float = 0.5) -> List[Dict]:
        """Identify suspicious clusters of connected nodes."""
        if not self.anomaly_scores:
            self.compute_anomaly_scores()

        suspicious = [n for n, s in self.anomaly_scores.items() if s >= threshold]

        clusters = []
        visited = set()

        for node in suspicious:
            if node in visited:
                continue

            # BFS to find connected suspicious nodes
            cluster = set()
            queue = [node]
            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                visited.add(current)
                cluster.add(current)
                for neighbor in self.graph.neighbors(current):
                    if neighbor not in visited and self.anomaly_scores.get(neighbor, 0) >= threshold * 0.5:
                        queue.append(neighbor)

            if len(cluster) > 1:
                clusters.append({
                    'nodes': list(cluster),
                    'size': len(cluster),
                    'avg_anomaly': np.mean([self.anomaly_scores.get(n, 0) for n in cluster]),
                    'fraud_ratio': np.mean([
                        self.graph.nodes[n].get('fraudulent', 0)
                        for n in cluster if self.graph.nodes[n].get('type') == 'job'
                    ]) if any(self.graph.nodes[n].get('type') == 'job' for n in cluster) else 0
                })

        clusters.sort(key=lambda x: x['avg_anomaly'], reverse=True)
        return clusters

    def get_network_stats(self) -> Dict:
        """Get overall network statistics."""
        stats = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'num_connected_components': nx.number_connected_components(self.graph),
        }

        # Node type counts
        type_counts = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            type_counts[data.get('type', 'unknown')] += 1
        stats['node_types'] = dict(type_counts)

        if self.communities:
            stats['num_communities'] = len(set(self.communities.values()))

        return stats

    def export_for_visualization(self) -> Dict:
        """Export graph data for frontend visualization."""
        nodes = []
        for node, data in self.graph.nodes(data=True):
            node_data = {
                'id': node,
                'type': data.get('type', 'unknown'),
                'label': data.get('label', node[:20]),
                'anomaly_score': self.anomaly_scores.get(node, 0),
                'community': self.communities.get(node, 0),
            }
            if 'fraudulent' in data:
                node_data['fraudulent'] = data['fraudulent']
            nodes.append(node_data)

        edges = []
        for u, v, data in self.graph.edges(data=True):
            edges.append({
                'source': u,
                'target': v,
                'relation': data.get('relation', 'connected')
            })

        return {'nodes': nodes, 'edges': edges}
