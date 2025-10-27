# Code Style Guidelines

## Philosophy
- **Fail fast**: Push error validation to leaf functions, let errors bubble up naturally
- **No silent failures**: Always raise exceptions for unexpected cases
- **Minimal but robust**: Essential validation only, no excessive error checking
- **Clear error messages**: Errors should tell you exactly what went wrong and where

## Error Handling
- **No try/catch at higher levels**: Let exceptions propagate naturally from leaf functions
- **Validate inputs at function entry**: Check types, shapes, and constraints upfront
- **Raise specific exceptions**: Use appropriate exception types (ValueError, TypeError, etc.)
- **Include context in error messages**: Show the problematic values when possible

## Code Structure
- **Single responsibility**: Each function does one thing well
- **Private functions**: Use `_` prefix for internal helper functions
- **Clear naming**: Function names should describe what they do
- **Minimal comments**: Only comment why, not what (explain non-obvious decisions)

## Function Design
- **Pure functions when possible**: Functions that don't modify inputs
- **Return meaningful values**: Functions should return what they compute
- **Fail on unexpected inputs**: Don't try to handle every edge case gracefully
- **Use type hints**: Help with understanding and debugging

## Example Good Pattern
```python
def _tet_volume(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculate volume of a single tetrahedron using scalar triple product."""
    if not isinstance(p0, np.ndarray) or p0.shape != (3,):
        raise ValueError("All points must be 3D numpy arrays")
    
    # ... computation logic ...
    
    return volume
```

## Example Bad Pattern
```python
def tet_volume(p0, p1, p2, p3):
    try:
        # lots of computation
        return volume
    except Exception as e:
        # generic error handling
        return np.nan  # silent failure!
```
