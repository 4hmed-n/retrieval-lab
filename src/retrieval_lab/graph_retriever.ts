// graph-based retrieval inspired by GraphRAG
// builds a simple entity graph from documents and uses it for better retrieval
// not a full GraphRAG implementation but captures the spirit

import type { Document } from './corpus';

interface Entity {
  name: string;
  documents: Set<string>;
  connections: Map<string, number>;  // entity -> strength
}

export class GraphRetriever {
  private entities: Map<string, Entity> = new Map();
  private documents: Map<string, Document> = new Map();

  /**
   * Build entity graph from documents.
   * Extracts keywords as entities and connects co-occurring entities.
   */
  fit(documents: Document[]): void {
    this.documents.clear();
    this.entities.clear();

    for (const doc of documents) {
      this.documents.set(doc.doc_id, doc);

      // extract keywords (simple: split by space, filter common words)
      const words = doc.text.toLowerCase()
        .split(/\s+/)
        .filter(w => w.length > 3 && !this.isStopWord(w));

      // add entities
      for (const word of words) {
        if (!this.entities.has(word)) {
          this.entities.set(word, {
            name: word,
            documents: new Set(),
            connections: new Map(),
          });
        }
        this.entities.get(word)!.documents.add(doc.doc_id);
      }

      // connect co-occurring entities
      const uniqueWords = [...new Set(words)];
      for (let i = 0; i < uniqueWords.length; i++) {
        for (let j = i + 1; j < uniqueWords.length; j++) {
          const e1 = uniqueWords[i];
          const e2 = uniqueWords[j];
          const entity1 = this.entities.get(e1)!;
          const entity2 = this.entities.get(e2)!;

          entity1.connections.set(e2, (entity1.connections.get(e2) || 0) + 1);
          entity2.connections.set(e1, (entity2.connections.get(e1) || 0) + 1);
        }
      }
    }
  }

  /**
   * Search using graph traversal.
   * Finds entities matching query, then expands to connected entities.
   */
  search(query: string, k: number = 10): Array<{ doc_id: string; score: number }> {
    const queryWords = query.toLowerCase()
      .split(/\s+/)
      .filter(w => w.length > 3 && !this.isStopWord(w));

    // find matching entities
    const matchedEntities = new Set<string>();
    for (const word of queryWords) {
      for (const [entityName, entity] of this.entities) {
        if (entityName.includes(word) || word.includes(entityName)) {
          matchedEntities.add(entityName);
        }
      }
    }

    // expand to connected entities
    const expandedEntities = new Set(matchedEntities);
    for (const entityName of matchedEntities) {
      const entity = this.entities.get(entityName);
      if (entity) {
        for (const [connected, strength] of entity.connections) {
          if (strength >= 2) {  // only strong connections
            expandedEntities.add(connected);
          }
        }
      }
    }

    // score documents based on entity matches
    const docScores = new Map<string, number>();
    for (const entityName of expandedEntities) {
      const entity = this.entities.get(entityName);
      if (entity) {
        for (const docId of entity.documents) {
          const isDirectMatch = matchedEntities.has(entityName);
          const score = isDirectMatch ? 1.0 : 0.5;
          docScores.set(docId, (docScores.get(docId) || 0) + score);
        }
      }
    }

    // sort and return top k
    const results = Array.from(docScores.entries())
      .map(([doc_id, score]) => ({ doc_id, score }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);

    return results;
  }

  private isStopWord(word: string): boolean {
    const stops = new Set(['the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out']);
    return stops.has(word);
  }
}
