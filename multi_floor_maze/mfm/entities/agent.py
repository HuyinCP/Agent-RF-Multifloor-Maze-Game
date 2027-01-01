"""Player resources, position and inventory."""


class AgentState:
    """Track inventory, health, movement and exploration."""

    def __init__(self, x, y, floor, hp=3, ammo=3, stamina=3):
        self.x, self.y, self.floor = x, y, floor
        self.hp, self.max_hp = hp, hp
        self.ammo, self.max_ammo = ammo, max(5, ammo)
        self.stamina, self.max_stamina = stamina, stamina
        self.noise_level = 0
        self.keys = 0
        self.last_dir = (1, 0)
        self.alive = True
        self.visited = set()
        self.steps = 0
        self.old_x, self.old_y = x, y

    def damage(self, n=1):
        self.hp = max(0, self.hp - n)
        self.alive = self.hp > 0

    def heal(self, n=1):
        self.hp = min(self.max_hp, self.hp + n)

    def add_ammo(self, n=2):
        self.ammo = min(self.max_ammo, self.ammo + n)

    def use_ammo(self):
        if self.ammo > 0:
            self.ammo -= 1
            return True
        return False

    def use_stamina(self):
        if self.stamina > 0:
            self.stamina -= 1
            return True
        return False

    def regen_stamina(self):
        self.stamina = min(self.max_stamina, self.stamina + 1)
