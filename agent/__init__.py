def __getattr__(name):
    # Importing the native BC learner must not require Gym/DMC or SAC utilities.
    if name in ('AIL', 'DAC', 'FOIL', 'BC'):
        from importlib import import_module
        return getattr(import_module('agent.' + name.lower()), name)
    raise AttributeError(name)


def make_agent(env, args):
    obs_dim = env.observation_space.shape[0]
    if args.agent.name == "ail":
        from agent.ail import AIL
        print('--> Using AIL agent')
        action_dim = env.action_space.shape[0]
        action_range = [
            float(env.action_space.low.min()),
            float(env.action_space.high.max())
        ]
        # TODO: Simplify logic
        args.agent.obs_dim = obs_dim
        args.agent.action_dim = action_dim
        agent = AIL(obs_dim, action_dim, action_range, args.train.batch, args)
    elif args.agent.name == "FOIL":
        from agent.foil import FOIL
        print('--> Using FOIL agent')
        action_dim = env.action_space.shape[0]
        action_range = [
            float(env.action_space.low.min()),
            float(env.action_space.high.max())
        ]
        # TODO: Simplify logic
        args.agent.obs_dim = obs_dim
        args.agent.action_dim = action_dim
        agent = FOIL(obs_dim, action_dim, action_range, args.train.batch, args)
    elif args.agent.name == "bc":
        from agent.bc import BC
        print('--> Using BC agent')
        action_dim = env.action_space.shape[0]
        action_range = [
            float(env.action_space.low.min()),
            float(env.action_space.high.max())
        ]
        # TODO: Simplify logic
        args.agent.obs_dim = obs_dim
        args.agent.action_dim = action_dim
        agent = BC(obs_dim, action_dim, action_range, args.train.batch, args)
    else:
        from agent.dac import DAC
        print('--> Using DAC agent')
        action_dim = env.action_space.shape[0]
        action_range = [
            float(env.action_space.low.min()),
            float(env.action_space.high.max())
        ]
        # TODO: Simplify logic
        args.agent.obs_dim = obs_dim
        args.agent.action_dim = action_dim
        agent = DAC(obs_dim, action_dim, action_range, args.train.batch, args)

    return agent
