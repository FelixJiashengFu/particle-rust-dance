// Whether the neighbor list outlives this step. The including shader declares `gate`, whose first
// word names the step that needs a new list. A second word other than zero asks for one always.
fn list_is_kept() -> bool {
    return gate.x != uniforms.modes.z && gate.y == 0u;
}
