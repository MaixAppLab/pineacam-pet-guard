"""Profile aliases are independent of the display language."""


def species_id(value):
    return {'猫': 'cat', '狗': 'dog'}.get(value, value) if isinstance(value, str) else None


def size_id(value):
    return {'小型': 'small', '中型': 'medium', '大型': 'large'}.get(value, value) if isinstance(value, str) else None


def editor_profile(pet):
    return dict(pet, species=species_id(pet.get('species')), size=size_id(pet.get('size')))