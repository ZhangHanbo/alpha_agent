import { useEffect, useState } from '../vendor/preact-hooks.js';
import { api, query } from './api.js';

export const terminal = (value) => ['finished', 'failed'].includes(value.status);

// Keep the last snapshot visible offline. Only the active subscription can change it.
export function useLiveFeed(id, evaluator, setLive, reportError) {
  const [log, setLog] = useState([]);
  const [connection, setConnection] = useState('connecting');
  useEffect(() => {
    if (!id) return;
    let active = true, socket, timer, cursor = -1, delay = 500, ended = false;
    const path = '/api/live/' + encodeURIComponent(id);
    setLog([]);
    setConnection('connecting');
    function receive(value, state) {
      if (!active || value.id !== id) return;
      ended = terminal(value);
      setConnection(ended ? 'ended' : state);
      setLive(value);
      cursor = value.cursor ?? cursor;
      setLog((current) => {
        const merged = new Map(current.map((item) => [item.cursor, item]));
        value.events.forEach((item) => merged.set(item.cursor, item));
        return [...merged.values()].sort((a, b) => a.cursor - b.cursor).slice(-2000);
      });
    }
    async function retry() {
      if (!active || ended) return;
      setConnection('reconnecting');
      try {
        const params = { evaluator: evaluator ? 1 : 0, after: cursor };
        const snapshot = await api(cursor < 0 && !evaluator ? path : query(path, params));
        receive(snapshot, 'polling');
      } catch (error) {
        if (active && [403, 404].includes(error.status)) {
          setConnection('unavailable');
          reportError(error);
          return;
        }
      }
      if (active && !ended) {
        timer = setTimeout(connect, delay);
        delay = Math.min(5000, delay * 2);
      }
    }
    function connect() {
      const address = new URL(path + '/feed', window.location.href);
      address.protocol = address.protocol === 'https:' ? 'wss:' : 'ws:';
      address.searchParams.set('after', cursor);
      if (evaluator) address.searchParams.set('evaluator', '1');
      socket = new WebSocket(address);
      socket.onmessage = (event) => {
        delay = 500;
        receive(JSON.parse(event.data), 'connected');
      };
      socket.onclose = retry;
    }
    connect();
    return () => { active = false; clearTimeout(timer); socket.close(); };
  }, [id, evaluator]);
  return { connection, log: evaluator ? log : log.filter((event) => event.channel !== 'evaluator') };
}
