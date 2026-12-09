"""Task orders for the continual and dynamic experiments."""
import random

from .datasets import TASKS


CL8 = "cifar10,cifar100,mnist,emnist,stl10,flowers102,eurosat,dtd".split(",")
CL16 = ("cifar10,cars,emnist,eurosat,cifar100,fashionmnist,fer2013,flowers102,"
        "food101,gtsrb,mnist,oxfordiiitpet,pcam,renderedsst2,resisc45,stl10").split(",")


def parse_names(value):
    names = [s.strip().lower() for s in value.split(",")]
    if len(names) < 2 or len(set(names)) != len(names) or set(names) - TASKS.keys():
        raise ValueError(f"Expected at least two distinct supported datasets: {value}")
    return names


def build_schedule(args):
    if args.timesteps:
        groups = [parse_names(value) for value in args.timesteps]
        return [sorted(group) for group in groups] if args.mode == "dynamic" else groups
    if args.mode == "continual":
        pool = parse_names(args.dataset_pool) if args.dataset_pool else {"cl8": CL8, "cl16": CL16}[args.preset]
        if not 2 <= args.start_size <= len(pool) or args.step_size < 1:
            raise ValueError("Invalid start size or step size")
        return [pool[:n] for n in range(args.start_size, len(pool), args.step_size)] + [pool.copy()]

    pool = parse_names(args.dataset_pool) if args.dataset_pool else list(TASKS)
    if not 2 <= args.min_k <= args.max_k <= len(pool) or args.num_timesteps < 1:
        raise ValueError("Invalid dynamic pool size, subset bounds or timestep count")
    rng = random.Random(args.env_seed)
    result = []
    for _ in range(args.num_timesteps):
        for _attempt in range(100):
            group = sorted(rng.sample(pool, rng.randint(args.min_k, args.max_k)))
            if not args.no_repeat_sets or group not in result:
                break
        result.append(group)
    return result
