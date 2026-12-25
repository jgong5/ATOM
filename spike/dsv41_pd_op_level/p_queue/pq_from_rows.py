"""pqueue_sim.pkl from a split's stage_rows.pkl 'sim' rows: {key: {front, wait (= pwait), queue}}. usage: pq_from_rows.py DIR"""
import pickle, sys
D = sys.argv[1]; rows = pickle.load(open(f'{D}/stage_rows.pkl', 'rb'))['sim']
pickle.dump({k: dict(front=x['front'], wait=x['pwait'], queue=x['front'] + x['pwait']) for k, x in rows.items()}, open(f'{D}/pqueue_sim.pkl', 'wb'))
print(len(rows))
