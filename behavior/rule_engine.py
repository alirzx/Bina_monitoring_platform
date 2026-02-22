import yaml
import logging

logger = logging.getLogger(__name__)

class RuleEngine:
    def __init__(self, rules_path):
        with open(rules_path, 'r') as f:
            self.rules = yaml.safe_load(f)['rules']
        logger.info(f"Loaded {len(self.rules)} rules from {rules_path}")

    def evaluate(self, buffer):
        """
        buffer: list of (frame, emotion, action) tuples.
        Returns list of Behavior objects.
        """
        behaviors = []
        # For simplicity, we'll just check the most recent frame and see if any rule matches.
        # In a real implementation, you'd look for sequences.
        if not buffer:
            return behaviors

        latest = buffer[-1]
        frame, emotion, action = latest

        for rule in self.rules:
            condition = rule['condition']
            # Very simplistic condition evaluation (replace with proper parser)
            if self._check_condition(condition, emotion, action):
                # Check duration: we need to see how long this condition has been true
                duration = self._count_consecutive(buffer, condition)
                if duration >= rule.get('min_duration', 1):
                    behaviors.append({
                        'name': rule['name'],
                        'severity': rule.get('severity', 1),
                        'start_frame': buffer[-duration][0] if duration > 0 else frame,
                        'end_frame': frame,
                        'duration': duration,
                        'confidence': 0.8   # placeholder
                    })
        return behaviors

    def _check_condition(self, condition, emotion, action):
        """Very basic placeholder – replace with actual condition parsing."""
        # Example: "emotion in ['angry','fear'] and action in ['fighting','punching']"
        # We'll just return True for testing.
        return True   # TODO: implement real condition evaluation

    def _count_consecutive(self, buffer, condition):
        """Count how many recent frames satisfy the condition."""
        count = 0
        for (frame, emo, act) in reversed(buffer):
            if self._check_condition(condition, emo, act):
                count += 1
            else:
                break
        return count