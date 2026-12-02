"""Conservative, offline preference commands. This is not an LLM."""
import re


def interpret_offline(message, prefs, search):
    state = dict(prefs)
    updates = {}
    # Explicit directives only; no inference of a candidate's skills.
    rules = {
        'mode': [(r'\b(?:any (?:work )?mode|all (?:work )?modes|any location)\b', 'Any'),
                 (r'\b(?:remote only|only remote|work remotely)\b', 'Remote'),
                 (r'\b(?:hybrid only|only hybrid)\b', 'Hybrid'),
                 (r'\b(?:on[- ]site only|only on[- ]site)\b', 'On-site')],
        'level': [(r'\b(?:any role type|all role types)\b', 'Any'),
                  (r'\b(?:internships only|only internships|interns only)\b', 'Intern'),
                  (r'\b(?:full[- ]time only|only full[- ]time)\b', 'Full-time')]
    }
    # Ignore negated or ambiguous directives rather than guessing.
    for field, patterns in rules.items():
        matches = {value for pattern, value in patterns if re.search(pattern, message, re.I)}
        if len(matches) == 1 and not re.search(r'\b(?:not|avoid|don.t|never|no longer)\b', message, re.I):
            updates[field] = matches.pop()
    goal = re.search(r'\b(?:focus on|goal\s*:)\s*([^;\n]+)', message, re.I)
    if goal and goal.group(1).strip():
        updates['goal'] = goal.group(1).strip()[:1000]
    state.update(updates)
    result = search(state)
    detail = ', '.join(f'{k}={v}' for k, v in updates.items()) if updates else 'No unambiguous supported directive found; preferences unchanged.'
    result['trace'].insert(0, {'tool':'offline_preference_parser','detail':detail})
    result['preferences'] = state
    result['message'] = 'Offline command mode: ' + detail
    return result
