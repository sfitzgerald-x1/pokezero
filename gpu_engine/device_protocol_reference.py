"""B2 owning protocol reference for offline public29 agreement comparison.

One factory caches original fold/encode/append JITs; every game has fresh
owning public state. This is diagnostic reference work, never a device selfplay
dependency. No engine events are reconstructed, no model/weights are loaded,
and no unsupported boundary aborts the caller's finite game cohort.
"""
import hashlib
import re


class _RetainEncoded:
    """Retain the SAME B2 encode result for the existing public29 appender. Under set_posterior_law the law encode
    is retained the same way, with the host fold's law inputs it consumed (as v5_live_protocol's serving backend)."""
    def __init__(self, functions):
        self.functions=functions;self.catalog=functions.catalog;self.step=functions.step
        self.captured=None;self.calls=0
        def encode(state, own, side):
            result=functions.encode_step(state,own,side)
            self.captured=(state,result,side,None);self.calls+=1
            return result
        self.encode_step=encode;self._encode=encode
        law=getattr(functions,'law_encode_step',None)
        def law_encode(state, own, side, post):
            result=law(state,own,side,post)
            self.captured=(state,result,side,post);self.calls+=1
            return result
        self.law_encode_step=None if law is None else law_encode;self._law_encode=self.law_encode_step

    def require_catalog(self,catalog):
        self.functions.require_catalog(catalog)
        if (catalog is not self.catalog or self.step is not self.functions.step
                or self.encode_step is not self._encode or self.law_encode_step is not self._law_encode):
            raise ValueError('original B2 compiled functions required')


class Factory:
    def __init__(self,catalog,public29_adapter,*,law_prior=None,contract=None):
        import jax
        from pokezero.live_protocol_runtime import CompiledEncoderFunctions
        from . import v5_observation
        if v5_observation.check_adapter(public29_adapter) is not catalog:
            raise ValueError('same B2 catalog and public29 adapter required')
        self.catalog=catalog;self.adapter=public29_adapter
        self.functions=CompiledEncoderFunctions(catalog)
        self.law_prior=law_prior;self.contract=contract
        if getattr(catalog.masks,'set_posterior_law',None) is None:
            self.append=jax.jit(lambda encoded,state,side:v5_observation.append_device(
                encoded,state,public29_adapter,observer_sides=side))
        else:
            # set_posterior_law: the tail from the SAME host-fold law inputs the B2 encode consumed (v5_live_protocol).
            self.append=jax.jit(lambda encoded,state,side,post:v5_observation.append_law_device(
                encoded,state,public29_adapter,observer_sides=side,law_inputs=post))
        self.streams=set();self.battles=set()

    def backend_game(self,*,owner_side,stream_id,battle_id):
        """An owning reader driven through the live owning actor's own backend (live_protocol_actor.JaxBackend): its
        ingest segments the channel at every request and consumes |win|/|tie| as terminal lifecycle controls; the
        view is the backend adapter's encode plus the public29 append, as in game()."""
        from pokezero.live_protocol_actor import JaxBackend
        if self.contract is None:raise ValueError('the owning backend needs the reader contract')
        if type(owner_side)is not int or owner_side not in (0,1):
            raise ValueError('absolute owning side required')
        if (owner_side,stream_id) in self.streams or (owner_side,battle_id) in self.battles:
            raise ValueError('duplicate owning game address')
        capture=_RetainEncoded(self.functions)
        backend=JaxBackend(self.contract,catalog=self.catalog,battle_id=battle_id,owner='p'+str(owner_side+1),
            stream_id=stream_id,compiled_functions=capture)
        if self.law_prior is not None:
            # Witness runs only: the approved literal law prior (K1 covers only the real source); serving never sets it.
            backend.adapter.law_prior=self.law_prior
        self.streams.add((owner_side,stream_id));self.battles.add((owner_side,battle_id))
        return BackendReference(backend,capture,self.append,owner_side)

    def game(self,*,owner_side,stream_id,battle_id):
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter
        if type(owner_side)is not int or owner_side not in (0,1):
            raise ValueError('absolute owning side required')
        if (owner_side,stream_id) in self.streams or (owner_side,battle_id) in self.battles:
            raise ValueError('duplicate owning game address')
        capture=_RetainEncoded(self.functions)
        adapter=JaxRecordedAdapter(self.catalog,owner_side=owner_side,compiled_functions=capture,law_prior=self.law_prior)
        adapter.reset(stream_id=stream_id,battle_id=battle_id)
        self.streams.add((owner_side,stream_id));self.battles.add((owner_side,battle_id))
        return Reference(adapter,capture,self.append,owner_side)


class Reference:
    def __init__(self,adapter,capture,append,owner_side):
        self.adapter=adapter;self.capture=capture;self.append=append;self.owner_side=owner_side
        self.request=None;self.prefix=hashlib.sha256();self.refusal=None
        self.request_count=0;self.raw_line_counts={}

    def _refuse(self,error,kind='ALL',column='ALL'):
        # Preserve the first lost prefix. Subsequent views cannot silently use
        # a stale fold or skip the unsupported line and regain qualification.
        if self.refusal is None:
            text=str(error)
            match=re.search(r'kind=([^ ]+)',text)
            self.refusal=dict(source='B2_PROTOCOL',kind=match.group(1)if match else kind,
                column=column,reason=type(error).__name__+': '+text[:2000])
        return dict(self.refusal)

    def feed(self,lines):
        """Actual seat-visible delta; refusal stays data for every later view."""
        if not isinstance(lines,(tuple,list)) or any(type(line)is not str for line in lines):
            return self._refuse(ValueError('literal owning protocol lines required'),'MALFORMED_LINE')
        public=[];request=self.request
        for line in lines:
            self.prefix.update((line+'\n').encode())
            pieces=line.split('|',2);kind=pieces[1]if len(pieces)>1 else 'MALFORMED_LINE'
            self.raw_line_counts[kind]=self.raw_line_counts.get(kind,0)+1
            if line.startswith('|request|'):
                self.request_count+=1
                try:
                    from pokezero.live_protocol_actor import _packet
                    request=_packet(line,'p'+str(self.owner_side+1))
                except (ValueError,TypeError,AttributeError)as error:
                    self._refuse(error,'request')
            else:public.append(line)
        if self.refusal is not None:return dict(self.refusal)
        try:self.adapter.feed(tuple(public))
        except Exception as error:return self._refuse(error)
        self.request=request
        return None

    def view(self):
        """Return a real B2+public29 view or a nonfatal structured refusal."""
        if self.refusal is not None:return None,dict(self.refusal)
        if self.request is None:
            return None,dict(source='B2_PROTOCOL',kind='request',column='ALL',reason='MISSING_OWN_REQUEST')
        try:
            import numpy as np
            before=self.capture.calls
            self.adapter.encode(self.request,owner_side=self.owner_side)
            if self.capture.calls!=before+1 or self.capture.captured is None:
                raise ValueError('one original B2 encode result required')
            state,encoded,side,post=self.capture.captured
            if (post is None)!=(getattr(self.capture.catalog.masks,'set_posterior_law',None) is None):
                raise ValueError('set_posterior_law encode capture differs from the catalog')
            if post is not None and post is not self.adapter.last_law_inputs:
                raise ValueError('law inputs changed during encode')
            result=self.append(encoded,state,side) if post is None else self.append(encoded,state,side,post)
            arrays={name:np.asarray(getattr(result,name))[0]for name in
                ('numeric_features','categorical_ids','token_type_ids','attention_mask','legal_action_mask','switch_targets')}
            arrays['admitted']=bool(np.asarray(result.admitted)[0])
            if not arrays['admitted']:
                return None,self._refuse(ValueError('public29 append refused'),'APPEND_PUBLIC29')
            return arrays,None
        except Exception as error:return None,self._refuse(error)

    def metadata(self):
        return dict(prefix_sha256=self.prefix.hexdigest(),owner_side=self.owner_side,
            request_count=self.request_count,raw_line_counts=dict(self.raw_line_counts),
            refusal=None if self.refusal is None else dict(self.refusal))


class BackendReference(Reference):
    """Reference over a live JaxBackend: feed() is the backend's own ingest (request segmentation and the terminal
    lifecycle control exactly as the live owning actor); the last own request seen is kept for view()."""
    def __init__(self,backend,capture,append,owner_side):
        super().__init__(backend.adapter,capture,append,owner_side)
        self.backend=backend;self.history=[];self.request_line=None;self.backend_encodes=0

    @property
    def terminal_line(self):
        return self.backend.terminal_lifecycle_line

    def feed(self,lines):
        if not isinstance(lines,(tuple,list)) or any(type(line)is not str for line in lines):
            return self._refuse(ValueError('literal owning protocol lines required'),'MALFORMED_LINE')
        if self.refusal is not None:return dict(self.refusal)
        request=self.request
        for line in lines:
            self.prefix.update((line+'\n').encode())
            pieces=line.split('|',2);kind=pieces[1]if len(pieces)>1 else 'MALFORMED_LINE'
            self.raw_line_counts[kind]=self.raw_line_counts.get(kind,0)+1
            if line.startswith('|request|'):
                self.request_count+=1
                from pokezero.live_protocol_actor import _packet
                try:request=_packet(line,'p'+str(self.owner_side+1))
                except (ValueError,TypeError,AttributeError)as error:return self._refuse(error,'request')
        try:self.backend.ingest(list(lines))
        except Exception as error:return self._refuse(error)
        self.request=request
        self.history.extend(lines)
        for line in lines:
            if line.startswith('|request|'):self.request_line=line
        return None

    def view(self):
        """The W view through the production backend's OWN encode path (live_protocol_actor.JaxBackend.encode: the
        namespace check, the no-encode-after-terminal rule, the request packet, the adapter's encode and the
        request-derived legal-mask agreement), never the adapter called directly; the captured B2 state then gets the
        public29 append. Returns (arrays, None) or (None, refusal)."""
        if self.refusal is not None:return None,dict(self.refusal)
        if self.request is None or self.request_line is None:
            return None,dict(source='B2_PROTOCOL',kind='request',column='ALL',reason='MISSING_OWN_REQUEST')
        try:
            import numpy as np
            from pokezero.live_protocol_actor import OwnerSnapshot
            before=self.capture.calls
            snapshot=OwnerSnapshot(self.backend.contract.namespace,self.backend.adapter.battle_id,self.backend.owner,0,
                                   int(np.asarray(self.backend.adapter.stream_ids)[0]),0,tuple(self.history),
                                   self.prefix.hexdigest(),self.request_count,self.request_line)
            _,targets=self.backend.encode(snapshot)
            self.backend_encodes+=1
            if self.capture.calls!=before+1 or self.capture.captured is None:
                raise ValueError('one original B2 encode result required')
            state,encoded,side,post=self.capture.captured
            if (post is None)!=(getattr(self.capture.catalog.masks,'set_posterior_law',None) is None):
                raise ValueError('set_posterior_law encode capture differs from the catalog')
            if post is not None and post is not self.adapter.last_law_inputs:
                raise ValueError('law inputs changed during encode')
            result=self.append(encoded,state,side) if post is None else self.append(encoded,state,side,post)
            arrays={name:np.asarray(getattr(result,name))[0]for name in
                ('numeric_features','categorical_ids','token_type_ids','attention_mask','legal_action_mask','switch_targets')}
            arrays['admitted']=bool(np.asarray(result.admitted)[0])
            if tuple(int(x) for x in arrays['switch_targets'])!=tuple(targets):
                raise ValueError('public29 switch targets differ from the backend encode\'s request targets')
            if not arrays['admitted']:
                return None,self._refuse(ValueError('public29 append refused'),'APPEND_PUBLIC29')
            return arrays,None
        except Exception as error:return None,self._refuse(error)
