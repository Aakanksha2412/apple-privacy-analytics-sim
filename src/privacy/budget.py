from dataclasses import dataclass


@dataclass
class PrivacyBudget:
    """
    Simple privacy budget tracker.
    """

    epsilon_total: float
    epsilon_used: float = 0.0

    def spend(self, epsilon: float) -> None:
        if self.epsilon_used + epsilon > self.epsilon_total:
            raise ValueError(
                f"Privacy budget exceeded: "
                f"{self.epsilon_used + epsilon} > {self.epsilon_total}"
            )
        self.epsilon_used += epsilon
