"""Correct unbound single-letter reads of a local Python loop index using syntax only."""
import ast
import builtins
import re
import symtable
from collections import Counter

_FENCE = re.compile(r"^```(?:python|py)?[ \t]*\r?\n(.*?)(?:\n```|\Z)",
                    re.DOTALL | re.MULTILINE | re.IGNORECASE)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*_FUNCTIONS, ast.ClassDef, ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


def _methods(tree, table):
    """Top-level functions and direct methods, never nested functions or closures."""
    for node in tree.body:
        if not isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            continue
        child = next((c for c in table.get_children()
                      if c.get_lineno() == node.lineno and c.get_name() == node.name), None)
        if child is None:
            continue
        if isinstance(node, ast.ClassDef):
            if isinstance(tree, ast.Module):
                yield from _methods(node, child)
        else:
            yield node, child


def _target_names(target):
    if isinstance(target, ast.Name):
        yield target
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            yield from _target_names(item)


def _eligible(table, module, index, stores):
    if not re.fullmatch("[A-Za-z]", index) or stores[index] != 1:
        return False
    other = index.swapcase()
    if index not in table.get_identifiers() or other not in table.get_identifiers():
        return False
    if other in vars(builtins) or other in module.get_identifiers():
        return False
    bound, read = table.lookup(index), table.lookup(other)
    return (bound.is_local() and not bound.is_parameter() and not bound.is_imported()
            and read.is_referenced() and read.is_global() and not read.is_declared_global())


def _edits(tree, module, source, boundary):
    lines = [0] + [m.end() for m in re.finditer(rb"\r\n?|\n", source)]

    def offset(node):
        return lines[node.lineno - 1] + node.col_offset

    def plain(node):
        # AST names are NFKC-normalized. Never replace a Unicode lookalike.
        start = offset(node)
        return (start >= boundary and node.end_col_offset == node.col_offset + 1
                and source[start:start + 1] == node.id.encode())

    for fn, table in _methods(tree, module):
        stores = Counter()
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                stores[node.id] += 1
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                # Some binding sites store the identifier directly, without a Name node.
                stores[node.name] += 1
            elif isinstance(node, ast.MatchMapping):
                stores[node.rest] += 1

        def visit(node, active, table=table, stores=stores):
            # Exclude nested scopes and all string content, including f-string expressions.
            if isinstance(node, (*_SCOPES, ast.JoinedStr)):
                return
            if isinstance(node, (ast.For, ast.AsyncFor)):
                local = dict(active)
                for target in _target_names(node.target):
                    if _eligible(table, module, target.id, stores) and plain(target):
                        local[target.id.swapcase()] = target.id
                # The target has not been assigned while evaluating the iterable.
                yield from visit(node.iter, active)
                for statement in node.body:
                    yield from visit(statement, local)
                for statement in node.orelse:
                    yield from visit(statement, active)
            elif isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load) and node.id in active and plain(node):
                    yield offset(node), ord(active[node.id])
            elif isinstance(node, ast.AnnAssign):
                if node.value is not None:
                    yield from visit(node.value, active)
            else:
                for child in ast.iter_child_nodes(node):
                    yield from visit(child, active)

        for statement in fn.body:
            yield from visit(statement, {})


def repair(text: str, prefix: str = "") -> str:
    """Return the complete generated text with only unambiguous loop reads corrected.

    A public function prefix supplies scope for continuation-only generations.
    The prefix is never copied into the returned text. Invalid syntax is left intact.
    """
    try:
        match = _FENCE.search(text)
        if match:
            # A fence embedded inside a Python string is data, even if it parses as code.
            for candidate in (text, prefix + text) if prefix else (text,):
                try:
                    ast.parse(candidate)
                except SyntaxError:
                    continue
                match = None
                break
        start, end = match.span(1) if match else (0, len(text))
        body = text[start:end]
        if prefix:
            try:
                complete = ast.parse(body)
            except SyntaxError:
                complete = None
            if complete and any(isinstance(n, (*_FUNCTIONS, ast.ClassDef)) for n in complete.body):
                prefix = ""
        code = prefix + body
        tree = ast.parse(code)
        if any((isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names))
               or (isinstance(n, ast.Name) and n.id in {"exec", "globals", "eval"})
               for n in ast.walk(tree)):
            return text
        module = symtable.symtable(code, "<generated>", "exec")
        source = bytearray(code.encode())
        boundary = len(prefix.encode())
        for pos, replacement in _edits(tree, module, source, boundary):
            source[pos] = replacement
        return text[:start] + source[boundary:].decode() + text[end:]
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return text
