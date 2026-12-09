// tree-structured retrieval
// instead of flat list, organize docs in a hierarchy
// makes retrieval faster for large corpora

import type { Document } from './corpus';

export interface TreeNode {
  id: string;
  children: TreeNode[];
  documents: Document[];
  centroid: number[];  // average embedding
}

export interface TreeConfig {
  maxLeafSize: number;  // max docs per leaf
  maxDepth: number;
}

export const DEFAULT_TREE_CONFIG: TreeConfig = {
  maxLeafSize: 50,
  maxDepth: 10,
};

/**
 * Build a simple tree from documents.
 *
 * This is a very basic implementation. Real tree retrieval uses:
 * - KD-trees
 * - Ball trees
 * - HNSW graphs
 *
 * This just splits by first letter for demo purposes.
 */
export function buildTree(documents: Document[], config: TreeConfig = DEFAULT_TREE_CONFIG): TreeNode {
  const root: TreeNode = {
    id: 'root',
    children: [],
    documents: [],
    centroid: [],
  };

  // group by first letter of first word
  const groups = new Map<string, Document[]>();

  for (const doc of documents) {
    const firstChar = (doc.text[0] || 'other').toLowerCase();
    if (!groups.has(firstChar)) {
      groups.set(firstChar, []);
    }
    const group = groups.get(firstChar);
    if (group) {
      group.push(doc);
    }
  }

  // create child nodes
  for (const [char, docs] of groups) {
    if (docs.length > config.maxLeafSize) {
      // split further (recursively, but lets not go too deep)
      const child = buildTree(docs, { ...config, maxDepth: config.maxDepth - 1 });
      child.id = char;
      root.children.push(child);
    } else {
      root.children.push({
        id: char,
        children: [],
        documents: docs,
        centroid: [],
      });
    }
  }

  return root;
}

/**
 * Search tree for relevant documents.
 */
export function searchTree(node: TreeNode, query: string, k: number = 10): Document[] {
  const results: Document[] = [];

  // if leaf node, search documents
  if (node.children.length === 0) {
    // simple keyword match
    for (const doc of node.documents) {
      if (doc.text.toLowerCase().includes(query.toLowerCase())) {
        results.push(doc);
      }
    }
    return results.slice(0, k);
  }

  // otherwise search children
  for (const child of node.children) {
    const childResults = searchTree(child, query, k);
    results.push(...childResults);

    if (results.length >= k) break;
  }

  return results.slice(0, k);
}
