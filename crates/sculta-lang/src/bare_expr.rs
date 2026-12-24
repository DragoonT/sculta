/// Suggest an assignment for a standalone mesh that would be silently dropped.
pub(crate) fn discarded_expr_error(
    stmt_line: usize,
    pipe_head: Option<(&str, &str, bool)>,
) -> String {
    let fix = match pipe_head {
        Some((id, op, chained)) => {
            let tail = if chained { " | ..." } else { "" };
            format!("prefix the statement with '{id} = ' (e.g. '{id} = {id} | {op}(...){tail}')")
        }
        None => "assign it to a part (e.g. 'name = ...')".to_string(),
    };
    format!("line {stmt_line}: standalone mesh expression would be discarded. To keep it, {fix}")
}

/// Record consumed and overlapping refined operands against the newly committed destination part.
pub(crate) fn mark_provenance(
    scene: &mut sculta_core::Scene,
    dst: &str,
    consumed: Vec<String>,
    refined: Vec<String>,
) {
    for src_name in consumed {
        if src_name != dst {
            scene.mark_consumed_operand(&src_name);
        }
    }
    if refined.is_empty() {
        return;
    }
    let dst_bb = scene.try_get_part(dst).map(|p| p.aabb());
    for ref_name in refined {
        if ref_name != dst {
            if let (Some(dbb), Some(src)) = (dst_bb, scene.try_get_part(&ref_name)) {
                if dbb.is_valid() && src.aabb().overlaps(&dbb, 0.0) {
                    scene.mark_consumed_operand(&ref_name);
                }
            }
        }
    }
}
