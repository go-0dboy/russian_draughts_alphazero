use russian_draughts_engine::{
    MctsArena, MctsEdge, MctsNode, NODE_EXPANDED,
};

#[test]
fn arena_allocates_stable_contiguous_indices() {
    let mut nodes = [MctsNode::EMPTY; 8];
    let mut edges = [MctsEdge::EMPTY; 32];
    let mut arena = MctsArena::new(&mut nodes, &mut edges);

    let root = arena.alloc_node().unwrap();
    let child = arena.alloc_node().unwrap();
    assert_eq!(root, 0);
    assert_eq!(child, 1);

    let range = arena.alloc_edges(7).unwrap();
    assert_eq!(range.first, 0);
    assert_eq!(range.count, 7);
    arena.set_expanded(root, range);

    assert_eq!(arena.node(root).first_edge, 0);
    assert_eq!(arena.node(root).edge_count, 7);
    assert_ne!(arena.node(root).flags & NODE_EXPANDED, 0);
}

#[test]
fn arena_has_no_hidden_growth() {
    let mut nodes = [MctsNode::EMPTY; 1];
    let mut edges = [MctsEdge::EMPTY; 1];
    let mut arena = MctsArena::new(&mut nodes, &mut edges);
    assert!(arena.alloc_node().is_ok());
    assert!(arena.alloc_node().is_err());
    assert!(arena.alloc_edges(1).is_ok());
    assert!(arena.alloc_edges(1).is_err());
}

#[test]
fn mcts_records_have_expected_compact_layout() {
    assert_eq!(core::mem::size_of::<MctsNode>(), 16);
    assert_eq!(core::mem::size_of::<MctsEdge>(), 24);
}
