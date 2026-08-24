#!/usr/bin/env python3
"""Import a .cypher file into Neo4j.

Handles APOC-style exports with :begin/:commit transaction delimiters
and the UNIQUE IMPORT LABEL / UNIQUE IMPORT ID cleanup pattern.

Usage:
    python graph/import_cypher.py --input graph/ontology-rnj.cypher
    python graph/import_cypher.py --input graph/ontology-rnj.cypher --cleanup
"""

import argparse
import re

from neo4j import GraphDatabase


def split_statements(content):
    """Split Cypher statements without splitting semicolons in string values."""
    statements = []
    start = 0
    quote = None
    escaped = False

    for index, character in enumerate(content):
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
        elif character in ('"', "'"):
            quote = character
        elif character == ";":
            statements.append(content[start:index].strip())
            start = index + 1

    statements.append(content[start:].strip())
    return [statement for statement in statements if statement]


def parse_cypher(content):
    """Parse a .cypher file into a list of executable statement strings.

    Handles :begin/:commit delimited transaction blocks and standalone
    statements (like CALL db.awaitIndexes(...)).
    """
    blocks = []
    current = []
    in_block = False

    for line in content.splitlines():
        stripped = line.strip()
        if stripped == ":begin":
            in_block = True
            current = []
        elif stripped == ":commit":
            in_block = False
            if current:
                blocks.extend(split_statements("\n".join(current)))
        elif in_block:
            current.append(line)
        elif stripped and not stripped.startswith(":"):
            blocks.append(stripped)

    return blocks


def make_idempotent(statement):
    """Make statements produced by APOC safe to execute more than once."""
    statement = re.sub(
        r"^CREATE VECTOR INDEX FOR ",
        "CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS FOR ",
        statement,
    )
    statement = re.sub(
        r"^CREATE CONSTRAINT UNIQUE_IMPORT_NAME ",
        "CREATE CONSTRAINT UNIQUE_IMPORT_NAME IF NOT EXISTS ",
        statement,
    )
    statement = re.sub(
        r"(?m)^CREATE \(n:`UNIQUE IMPORT LABEL`\{`UNIQUE IMPORT ID`: row\._id\}\)",
        "MERGE (n {`UNIQUE IMPORT ID`: row._id})",
        statement,
    )
    statement = re.sub(
        r"MATCH \((start):`UNIQUE IMPORT LABEL`\{`UNIQUE IMPORT ID`: row\.start\._id\}\)",
        r"MATCH (\1 {`UNIQUE IMPORT ID`: row.start._id})",
        statement,
    )
    statement = re.sub(
        r"MATCH \((end):`UNIQUE IMPORT LABEL`\{`UNIQUE IMPORT ID`: row\.end\._id\}\)",
        r"MATCH (\1 {`UNIQUE IMPORT ID`: row.end._id})",
        statement,
    )
    statement = re.sub(r"(?m)^CREATE \(start\)-\[r:", "MERGE (start)-[r:", statement)
    return statement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default="Neo4jAdmin")
    parser.add_argument("--input", default="D:\\Saras\\poc-scripts\\graph\\exported_nodes_and_relationships.cypher")
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove UNIQUE IMPORT LABEL and UNIQUE IMPORT ID after import",
    )
    args = parser.parse_args()

    with open(args.input, encoding="utf-8-sig") as f:
        content = f.read()
    content = content.replace("\f", "\\u000c")

    blocks = parse_cypher(content)
    print(f"Parsed {len(blocks)} statement block(s) from {args.input}")

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    try:
        with driver.session() as s:
            for i, block in enumerate(blocks):
                block = make_idempotent(block)
                preview = block.splitlines()[0][:100]
                print(f"  [{i + 1}/{len(blocks)}] {preview}...")
                s.run(block)

            if args.cleanup:
                s.run(
                    "MATCH (n:`UNIQUE IMPORT LABEL`) "
                    "REMOVE n:`UNIQUE IMPORT LABEL`"
                )
                print("  Cleaned up UNIQUE IMPORT LABEL (preserved UNIQUE IMPORT ID)")

        print("Import complete.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
