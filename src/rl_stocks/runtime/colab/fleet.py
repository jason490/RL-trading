"""Concurrent named runtimes with one aggregate meter and bounded owned cleanup."""
import argparse
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import time
import uuid

from rl_stocks.core.provenance import repository_state
from rl_stocks.runtime.colab.artifacts import validate_archive
from rl_stocks.runtime.colab.budget import BudgetStop,execution_window,parse_usage
from rl_stocks.runtime.colab.fleet_budget import FleetBudget
from rl_stocks.runtime.colab.jobs import validate_plan
from rl_stocks.runtime.colab.payloads import prepare_payload
from rl_stocks.runtime.colab.transport import connection_lost,worker_not_started


class Command:
    def __init__(self,command,args,root,path,timeout,env=None):
        self.path=path;path.parent.mkdir(parents=True,exist_ok=True)
        self.output=path.open('w');os.chmod(path,0o600)
        self.process=subprocess.Popen(command+args,cwd=root,stdout=self.output,stderr=self.output,
            stdin=subprocess.DEVNULL,start_new_session=True,env=env)
        self.started=time.monotonic();self.timeout=timeout

    def poll(self):return self.process.poll()
    def expired(self):return time.monotonic()-self.started>self.timeout
    def close(self):self.output.close()
    def terminate(self):
        if self.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid,signal.SIGKILL);self.process.wait(timeout=5)
        self.close()


class CLI:
    def __init__(self,root,python):
        self.root=root;self.command=[str(python),str(root/'scripts/colab_safe.py')]
    def short(self,args,timeout=25):
        p=subprocess.run(self.command+args,cwd=self.root,capture_output=True,text=True,timeout=timeout,stdin=subprocess.DEVNULL)
        if p.returncode:raise RuntimeError('Colab command failed: '+args[0])
        return p.stdout
    def launch(self,args,path,timeout):return Command(self.command,args,self.root,path,timeout)


@dataclass
class Runtime:
    task:dict
    session:str
    payload:Path|None=None
    phase:str='pending'
    command:object=None
    snapshot:object=None
    sequence:int=0
    install_retries:int=0
    exec_retries:int=0
    probe_failures:int=0
    download_attempts:int=0
    stop_attempts:int=0
    exec_deadline:float=0.
    probe_due:float=0.
    snapshot_due:float=0.
    cancelled:bool=False
    snapshot_sequence:int=0
    snapshot_candidate:Path|None=None


def validate_tasks(tasks,root):
    if not isinstance(tasks,list) or not tasks:raise ValueError('nonempty task list required')
    seen=set();result=[]
    for task in tasks:
        if set(task)!={'id','dataset','plan'} or not re.fullmatch(r'[A-Za-z0-9_-]+',task['id']) or task['id'] in seen:
            raise ValueError('unique safe task IDs and exact task fields required')
        validate_plan(task['plan']);plan=task['plan']
        if plan.get('version') == 46:
            raise ValueError('task screen awaits accepted profile binding and asynchronous artifact verification')
        if plan['accelerator']=='A100' and not any(not j['smoke'] for j in plan['jobs']):
            raise ValueError('A100 requires research, not smoke-only allocation')
        dataset=(root/task['dataset']).resolve()
        if not (dataset/'dataset.json').is_file():raise ValueError('immutable dataset missing')
        if plan.get('version') in (44, 45, 47, 48):
            from rl_stocks.core.contracts import digest
            from rl_stocks.training.task_conditioning import validate_type_manifest
            payload = json.loads((dataset / 'dataset.json').read_text())
            evidence = json.loads((root / 'configs/universes/task_types_research_initial_v1.json').read_text())
            if (dataset.name != plan['dataset_contract']['identity']
                    or digest(payload) != dataset.name
                    or validate_type_manifest(payload, evidence) != plan['type_manifest_sha256']):
                raise ValueError('bound reviewed task smoke inputs required')
        if plan.get('version') in (41,42,43):
            from rl_stocks.training.recurrent_comparison_profile import validate_panel
            from rl_stocks.training.recurrent_comparison_starts import accept
            payload=json.loads((dataset/'dataset.json').read_text())
            validate_panel(payload)
            accept(root/'.runtime/recurrent-comparison-starts-v1')
            if dataset.name!=plan['dataset_contract']['identity']:
                raise ValueError('fixed comparison profile dataset identity required')
        if plan.get('version') == 40:
            from rl_stocks.training.recurrent_environment_spec import validate_view
            from rl_stocks.core.contracts import digest
            payload=json.loads((dataset/'dataset.json').read_text())
            validate_view(payload)
            if dataset.name!=plan['dataset_contract']['identity'] or digest(payload)!=dataset.name:
                raise ValueError('fixed recurrent environment smoke input identity required')
        if plan.get('version') == 39:
            from rl_stocks.training.sac_update_input import validate_payload
            from rl_stocks.training.crossq_assets import validate_assets
            from rl_stocks.core.contracts import digest
            payload=json.loads((dataset/'dataset.json').read_text())
            validate_payload(payload)
            validate_assets()
            if dataset.name!=plan['dataset_contract']['identity'] or digest(payload)!=dataset.name:
                raise ValueError('fixed recurrent smoke training input identity required')
        if plan.get('version') == 38:
            from rl_stocks.training.sac_update_input import validate_payload
            from rl_stocks.training.crossq_assets import validate_assets
            from rl_stocks.core.contracts import digest
            payload=json.loads((dataset/'dataset.json').read_text())
            validate_payload(payload)
            validate_assets()
            if dataset.name!=plan['dataset_contract']['identity'] or digest(payload)!=dataset.name:
                raise ValueError('fixed numerical diagnostic input identity required')
        if plan.get('version') == 37:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.crossq_context import validate_payload
            from rl_stocks.training.crossq_assets import validate_assets
            from rl_stocks.training.crossq_runtime import validate_runtime_profile
            if not plan['crossq_study']['smoke']:
                validate_runtime_profile(plan['runtime_acceptance'], root)
            validate_assets()
            if dataset.name != plan['dataset_contract']['identity']:
                raise ValueError('CrossQ dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==36:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.treasury_context import validate_payload
            from rl_stocks.training.treasury_initialization import validate_assets
            from rl_stocks.training.treasury_runtime import validate_runtime_profile
            c=plan['treasury_study']
            if not c['smoke']:
                validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_assets()
            if dataset.name!=plan['dataset_contract']['identity']:
                raise ValueError('Treasury dataset identity mismatch')
            validate_payload(read_dataset(dataset),c['arm'])
        if plan.get('version')==35:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.gae_context import validate_payload
            from rl_stocks.training.gae_initialization import validate_assets
            from rl_stocks.training.gae_runtime import validate_runtime_profile
            if not plan['gae_study']['smoke']:
                validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_assets()
            if dataset.name!=plan['dataset_contract']['identity']:
                raise ValueError('GAE dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==34:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.vix_context import validate_payload,initialization_spec
            from rl_stocks.training.vix_runtime import validate_runtime_profile
            c=plan['vix_study']
            if not c['smoke']:
                validate_runtime_profile(plan['runtime_acceptance'],root)
            initialization_spec(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:
                raise ValueError('VIX dataset identity mismatch')
            validate_payload(read_dataset(dataset),c['arm'])
        if plan.get('version')==33:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.distributional_critics import validate_payload
            from rl_stocks.training.distributional_assets import initialization_spec
            from rl_stocks.training.distributional_runtime import validate_runtime_profile
            c=plan['critic_study']
            if not c['smoke']:
                validate_runtime_profile(plan['runtime_acceptance'],root)
            initialization_spec(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:
                raise ValueError('critic dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==32:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.market_context import validate_payload,validate_initialization_assets,validate_runtime_profile
            c=plan['market_study']
            if not c['smoke']:validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('market dataset identity mismatch')
            validate_payload(read_dataset(dataset),c['arm'])
        if plan.get('version')==30:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.input_clipping import validate_payload,validate_initialization_assets,validate_runtime_profile
            c=plan['clipping_study']
            if not c['smoke']:validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('clipping dataset identity mismatch')
            validate_payload(read_dataset(dataset),c['arm'])
        if plan.get('version')==28:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.training_history import validate_payload,validate_initialization_assets,validate_runtime_profile
            c=plan['recency_study']
            if not c['smoke']:validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('history dataset identity mismatch')
            validate_payload(read_dataset(dataset),c['arm'])
        if plan.get('version')==31:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.squashed_actions import validate_payload,validate_initialization_assets,validate_runtime_profile
            c=plan['squashed_study']
            if not c['smoke']:validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('squashed dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==29:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.recurrent_regularization import validate_payload,validate_initialization_assets,validate_runtime_profile
            c=plan['l2_study']
            if not c['smoke']:validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('l2 dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==27:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.recurrent_capacity import validate_payload,validate_initialization_assets,validate_runtime_profile
            c=plan['capacity_study']
            if not c['smoke']:validate_runtime_profile(plan['runtime_acceptance'],root)
            validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('capacity dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==26:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.session_context import validate_payload,validate_initialization_assets
            c=plan['session_study'];validate_initialization_assets(c['arm'],c['seed'],c['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('session dataset identity mismatch')
            validate_payload(read_dataset(dataset),c['arm'])
        if plan.get('version')==25:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.recurrent_guard import validate_payload,validate_initialization_assets
            validate_initialization_assets(plan['guard_study']['seed'],plan['guard_study']['smoke'])
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('update-guard dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==24:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.recurrent_cash import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('cash-choice dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==23:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.recurrent_alignment import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('alignment dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==22:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.recurrent_state import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('recurrent state dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==21:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.sac_discount import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('discount dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==20:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.sac_regularization import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('regularization dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==19:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.diversity import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('diversity task dataset identity mismatch')
            validate_payload(read_dataset(dataset),plan['diversity_study']['arm'])
        if plan.get('version')==18:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.td3_state import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('TD3 state task dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==17:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.sac_temperature import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('temperature task dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==16:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.sac_state import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('SAC state task dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        if plan.get('version')==15:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.history.spec import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('historical task dataset identity mismatch')
            validate_payload(read_dataset(dataset),plan['history_study']['arm'])
        if plan.get('version')==12:
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.runtime.colab.jobs import validate_context_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('trend-context task dataset identity mismatch')
            validate_context_payload(read_dataset(dataset),plan)
        if plan.get('version') in (13,14,49,50,51):
            from rl_stocks.data.generation.datasets import read_dataset
            from rl_stocks.training.supervised.spec import validate_payload
            if dataset.name!=plan['dataset_contract']['identity']:raise ValueError('signal task dataset identity mismatch')
            validate_payload(read_dataset(dataset))
        result.append({**task,'dataset':str(dataset)});seen.add(task['id'])
    return result


class Fleet:
    def __init__(self,root,cli,tasks,concurrency,state_path,study_limit=None,study_start=None):
        if type(concurrency) is not int or concurrency<1:raise ValueError('positive configurable concurrency required')
        self.root=Path(root).resolve();self.cli=cli;self.tasks=validate_tasks(tasks,self.root)
        self.concurrency=concurrency;self.state_path=Path(state_path)
        self.budget=FleetBudget(self.root/'.runtime/usage-ledger.json')
        self.allocation_plan_seconds=None
        if any(t['plan'].get('version') in (49,50,51) for t in self.tasks):
            if self.tasks[0]['plan']['version'] in (50,51):
                from rl_stocks.runtime.colab.boosting_review import admission
            else:
                from rl_stocks.runtime.colab.boosting_runtime import admission
            if len(self.tasks)!=1 or concurrency!=1 or self.tasks[0]['plan']['version'] not in (49,50,51):
                raise ValueError('one dedicated residual boosting CPU job required')
            study_limit,study_start=admission(self.root,self.budget.ledger,True) if self.tasks[0]['plan']['version']==51 else admission(self.root,self.budget.ledger)
            self.allocation_plan_seconds=[7200]
        if any(t['plan'].get('version') == 48 for t in self.tasks):
            from rl_stocks.training.task_reference_runtime import admit
            from rl_stocks.training.task_runtime import shared_budget
            if len(self.tasks) != 1 or concurrency != 1 or self.tasks[0]['plan']['version'] != 48:
                raise ValueError('one dedicated fixed reference candidate CPU task required')
            self.reference_admission = admit(self.root, self.budget.ledger)
            study_limit, study_start = shared_budget(self.budget.ledger, study_limit, study_start)
            self.allocation_plan_seconds = [7200]
        if any(t['plan'].get('version') == 47 for t in self.tasks):
            from rl_stocks.training.task_execution import verify_execution, review_spec
            from rl_stocks.training.task_runtime import shared_budget
            roles = [t['plan'].get('task_screen', {}).get('task_role') for t in self.tasks]
            if any(t['plan'].get('version') != 47 for t in self.tasks):
                raise ValueError('dedicated reviewed task screen fleet required')
            self.budget = FleetBudget(self.root / '.runtime/usage-ledger.json', allocation_limit_seconds=9000)
            self.task_execution_acceptance = verify_execution(self.root, self.budget.ledger, roles)
            study_limit, study_start = shared_budget(self.budget.ledger, study_limit, study_start)
            self.allocation_plan_seconds = [review_spec()['allocation_seconds'][role] for role in roles]
        if any(t['plan'].get('version') == 45 for t in self.tasks):
            from rl_stocks.training.task_runtime import shared_budget, verify_all_smokes
            if len(self.tasks) != 1 or concurrency != 1:
                raise ValueError('one dedicated CPU task profile allocation required')
            if (self.root / '.runtime/task-conditioning-profile-allocation-v1.json').exists():
                raise ValueError('task profile already claimed; no automatic retry')
            verify_all_smokes(self.root, self.budget.ledger)
            study_limit, study_start = shared_budget(self.budget.ledger, study_limit, study_start)
            self.allocation_plan_seconds = [7200]
        if any(t['plan'].get('version') == 44 for t in self.tasks):
            from rl_stocks.training.task_runtime import shared_budget, validate_smoke_roles
            roles = [t['plan'].get('task_smoke', {}).get('task_role') for t in self.tasks]
            if any(t['plan'].get('version') != 44 for t in self.tasks):
                raise ValueError('dedicated task smoke fleet required')
            validate_smoke_roles(self.root, self.budget.ledger, roles)
            study_limit, study_start = shared_budget(self.budget.ledger, study_limit, study_start)
            self.allocation_plan_seconds = [7200] * len(self.tasks)
        if any(t['plan'].get('version')==43 for t in self.tasks):
            from rl_stocks.training.recurrent_comparison import protocol
            from rl_stocks.training.recurrent_screen_spec import verify_profile,specification
            from rl_stocks.training.recurrent_screen_runtime import shared_screen_budget
            if (len(self.tasks)!=3 or any(t['plan'].get('version')!=43 for t in self.tasks)
                    or {t['plan']['comparison_screen']['arm'] for t in self.tasks}!=set(protocol()['arms'])):
                raise ValueError('screen requires exactly the three fixed seed11 roles')
            self.budget=FleetBudget(self.root/'.runtime/usage-ledger.json',allocation_limit_seconds=21600)
            study_limit,study_start=shared_screen_budget(self.budget.ledger,study_limit,study_start)
            self.screen_profile_acceptance=verify_profile(self.root)
            self.allocation_plan_seconds=[specification()['allocation_seconds'][t['plan']['comparison_screen']['arm']] for t in self.tasks]
        if any(t['plan'].get('version') == 42 for t in self.tasks):
            if len(self.tasks)!=1 or concurrency!=1 or self.tasks[0]['plan'].get('version')!=42:
                raise ValueError('reviewed profile requires exactly one dedicated CPU allocation')
            from rl_stocks.training.recurrent_execution_review import shared_reviewed_profile_budget
            study_limit,study_start=shared_reviewed_profile_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version') == 41 for t in self.tasks):
            if len(self.tasks)!=1 or concurrency!=1 or self.tasks[0]['plan'].get('version')!=41:
                raise ValueError('comparison profiling requires exactly one dedicated CPU allocation')
            from rl_stocks.training.recurrent_comparison_runtime import shared_profile_budget
            study_limit,study_start=shared_profile_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version') == 40 for t in self.tasks):
            if len(self.tasks)!=1 or concurrency!=1 or self.tasks[0]['plan'].get('version')!=40:
                raise ValueError('environment smoke requires exactly one dedicated CPU allocation')
            from rl_stocks.training.recurrent_environment_runtime import shared_budget
            study_limit,study_start=shared_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version') == 39 for t in self.tasks):
            if len(self.tasks)!=1 or concurrency!=1 or self.tasks[0]['plan'].get('version')!=39:
                raise ValueError('recurrent SAC smoke requires exactly one dedicated CPU allocation')
            from rl_stocks.training.recurrent_sac_smoke_runtime import shared_budget
            study_limit,study_start=shared_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version') == 38 for t in self.tasks):
            if len(self.tasks)!=1 or concurrency!=1 or self.tasks[0]['plan'].get('version')!=38:
                raise ValueError('numerical diagnostic requires exactly one dedicated CPU allocation')
            from rl_stocks.training.sac_update_runtime import shared_budget
            study_limit,study_start=shared_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version') == 37 for t in self.tasks):
            if any(t['plan'].get('version') != 37 for t in self.tasks):
                raise ValueError('CrossQ study requires its own shared-budget fleet')
            from rl_stocks.training.crossq_runtime import shared_study_budget
            study_limit, study_start = shared_study_budget(self.budget.ledger, study_limit, study_start)
        if any(t['plan'].get('version')==36 for t in self.tasks):
            if any(t['plan'].get('version')!=36 for t in self.tasks):
                raise ValueError('Treasury study requires its own shared-budget fleet')
            from rl_stocks.training.treasury_runtime import shared_study_budget
            study_limit,study_start=shared_study_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version')==35 for t in self.tasks):
            if any(t['plan'].get('version')!=35 for t in self.tasks):
                raise ValueError('GAE study requires its own shared-budget fleet')
            from rl_stocks.training.gae_runtime import shared_study_budget
            study_limit,study_start=shared_study_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version')==34 for t in self.tasks):
            if any(t['plan'].get('version')!=34 for t in self.tasks):
                raise ValueError('VIX study requires its own shared-budget fleet')
            from rl_stocks.training.vix_runtime import shared_study_budget
            study_limit,study_start=shared_study_budget(self.budget.ledger,study_limit,study_start)
        if any(t['plan'].get('version')==33 for t in self.tasks):
            from rl_stocks.training.distributional_runtime import shared_study_budget
            study_limit,study_start=shared_study_budget(self.budget.ledger,study_limit,study_start)
        self.name='rl-stocks-fleet-'+uuid.uuid4().hex[:12]
        self.actors=[Runtime(t,'rl-stocks-'+t['plan']['accelerator'].lower()+'-'+uuid.uuid4().hex[:12]) for t in self.tasks]
        self.state={'fleet':self.name,'status':'preflight','completed':{},'initial_ledger_units':self.budget.ledger.value['consumed']}
        self.study_budget=None
        if study_start is not None and study_limit is None:raise ValueError('study start requires an allowance')
        if study_limit is not None:
            baseline=self.budget.ledger.value['consumed'] if study_start is None else study_start
            if not math.isfinite(study_limit) or study_limit<=0 or not math.isfinite(baseline) or not 0<=baseline<=self.budget.ledger.value['consumed']:
                raise ValueError('positive finite study allowance and valid existing baseline required')
            self.study_budget={'start_units':baseline,'limit_units':study_limit}
            self.state['study_budget']=self.study_budget
        self.last_meter=0.;self.fatal=None;self.interrupted=False

    def guard_study(self,seconds=60):
        if self.study_budget is None:return
        ledger=self.budget.ledger;active=self.budget.active
        projected=ledger.value['consumed']-self.study_budget['start_units']+(
            ledger.clock()-active['last_time']+max(360,seconds))*(active['rate']+.01)/3600
        if projected>=self.study_budget['limit_units']:
            self.state['study_budget_stopped']=True;self.save()
            ledger.value['budget_stopped']=True
            active['stop_reason']='study allowance exhausted; stop owned fleet and require review'
            ledger.save();raise BudgetStop(active['stop_reason'])

    def save(self):
        self.state['sessions']={a.session:{'task':a.task['id'],'phase':a.phase} for a in self.actors if a.phase!='pending'}
        self.state_path.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.state_path.with_suffix('.tmp')
        with temporary.open('w') as stream:
            os.chmod(temporary,0o600);json.dump(self.state,stream,indent=2);stream.flush();os.fsync(stream.fileno())
        temporary.replace(self.state_path)

    def meter(self):
        self.last_meter=time.monotonic()
        try:
            usage=parse_usage(self.cli.short(['usage']))
            listing=self.cli.short(['sessions'])
        except Exception:
            if self.interrupted:raise KeyboardInterrupt()
            self.budget.halt('aggregate usage unavailable; stop all owned sessions')
        self.budget.observe(usage)
        rows=re.findall(r'^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:',listing,re.M)
        if not rows and 'No active sessions found' not in listing:
            self.budget.halt('assignment ownership listing unavailable')
        children=self.budget.active['children']
        endpoints={c.get('endpoint') for c in children.values() if c.get('endpoint')}
        if any(name not in children and endpoint not in endpoints for name,endpoint in rows):
            self.budget.halt('unowned account assignment detected')
        return usage

    def launch(self,a,phase,args,timeout,teardown=False):
        if not teardown:
            self.guard_study(timeout);self.budget.guard(a.session,timeout)
        a.phase=phase;a.sequence+=1
        path=self.root/'.runtime'/a.session/f'{phase}-{a.sequence}-output.txt'
        a.command=self.cli.launch(args,path,timeout)
        self.budget.active['children'][a.session]['phase']=phase
        self.budget.ledger.save();self.save()

    def download(self,a,phase,remote,name,timeout=120,teardown=False):
        output=self.root/'artifacts/colab'/a.session;output.mkdir(parents=True,exist_ok=True)
        self.launch(a,phase,['download','-s',a.session,remote,str(output/name)],timeout,teardown)

    def execute(self,a,preserve_deadline=False):
        child=self.budget.active['children'][a.session]
        long=any(j['steps']>=50000 for j in a.task['plan']['jobs'])
        preferred=6600 if any(j['steps']==250000 for j in a.task['plan']['jobs']) else 5400 if long else 1800
        if self.budget.active.get('allocation_plan_seconds') is not None and child.get('allocation_seconds',0)>7200:
            preferred=child['allocation_seconds']
        if a.task['plan'].get('version') in (48,49,50,51):preferred=7200
        timeout=execution_window(child['deadline']-time.time(),preferred,900 if a.task['plan'].get('version') in (49,50,51) else 600 if long else 300)
        if preserve_deadline:
            timeout=min(timeout,a.exec_deadline-time.monotonic())
            if timeout<=20:raise TimeoutError('existing remote execution deadline')
        next_deadline=time.monotonic()+timeout
        a.exec_deadline=min(a.exec_deadline,next_deadline) if preserve_deadline else next_deadline
        a.snapshot_due=time.monotonic()+60
        args=['exec','-s',a.session,'--timeout',str(timeout),'-f',str(self.root/'scripts/remote_smoke.py')]
        if a.task['plan'].get('version') in (49,50,51):args+=['--env','RL_ALLOCATION_DEADLINE='+str(child['deadline'])]
        self.launch(a,'exec',args,timeout)

    def stop(self,a):
        if a.command:a.command.terminate();a.command=None
        if a.snapshot:a.snapshot.terminate();a.snapshot=None
        a.stop_attempts+=1
        self.budget.active['children'][a.session]['status']='stopping'
        self.launch(a,'stop',['stop','-s',a.session],30,teardown=True)

    def cancel(self,a):
        if a.phase in ('pending','done','stop','verify','salvage'):return
        was_running=a.exec_deadline>0;a.cancelled=True
        if a.command:a.command.terminate();a.command=None
        if a.snapshot:a.snapshot.terminate();a.snapshot=None
        if was_running and not self.budget.ledger.value['budget_stopped']:
            try:
                name='salvage-checkpoint.tar.gz' if a.task['plan'].get('version') in (48,49,50,51) else 'checkpoint.tar.gz'
                self.download(a,'salvage','/content/research-checkpoint.tar.gz',name,45)
                return
            except Exception:pass
        self.stop(a)

    def fail(self,error):
        if self.fatal is None:
            self.fatal=type(error).__name__;self.state.update(status='stopping',error_type=self.fatal);self.save()
        for a in self.actors:self.cancel(a)

    def snapshot(self,a):
        if a.snapshot:
            code=a.snapshot.poll()
            if code is not None or a.snapshot.expired():
                if code is None:a.snapshot.terminate()
                else:a.snapshot.close()
                if code==0:
                    child=self.budget.active['children'][a.session]
                    if a.task['plan'].get('version') in (48,49,50,51):
                        from rl_stocks.runtime.colab.task_reference_snapshots import retain
                        target=self.root/'artifacts/colab'/a.session/f'checkpoint-{a.snapshot_sequence:06d}.tar.gz'
                        try:
                            record=retain(a.snapshot_candidate,target,child.get('snapshots',[]))
                            if record:
                                child.setdefault('snapshots',[]).append(record)
                                child['retrieved'].append(str(target))
                        except (OSError,EOFError,ValueError,tarfile.TarError):
                            child['snapshot_validation_failures']=child.get('snapshot_validation_failures',0)+1
                    else:
                        path=str(self.root/'artifacts/colab'/a.session/'checkpoint.tar.gz')
                        if path not in child['retrieved']:child['retrieved'].append(path)
                    self.budget.ledger.save()
                a.snapshot=None
        if a.phase in ('exec','ready','await_export') and not a.snapshot and time.monotonic()>=a.snapshot_due:
            self.budget.guard(a.session,50)
            folder=self.root/'artifacts/colab'/a.session;folder.mkdir(parents=True,exist_ok=True)
            if a.task['plan'].get('version') in (48,49,50,51):
                a.snapshot_sequence+=1
                a.snapshot_candidate=folder/f'checkpoint-{a.snapshot_sequence:06d}.partial.tar.gz'
                destination=a.snapshot_candidate
            else:destination=folder/'checkpoint.tar.gz'
            a.snapshot=self.cli.launch(['download','-s',a.session,'/content/research-checkpoint.tar.gz',str(destination)],
                self.root/'.runtime'/a.session/'snapshot-output.txt',45)
            a.snapshot_due=time.monotonic()+(300 if a.task['plan'].get('version') in (48,49,50,51) else 60)

    def completed_command(self,a,code,path):
        phase=a.phase;child=self.budget.active['children'][a.session]
        if phase=='new':
            if code:raise RuntimeError('runtime allocation failed')
            raw=json.loads((self.root/'.runtime/sessions.json').read_text())
            child['endpoint']=raw.get(a.session,{}).get('endpoint');child['status']='active'
            usage=self.meter()
            if child['accelerator']!='CPU' and usage.rate<=0:self.budget.halt('GPU consumption rate unavailable')
            self.launch(a,'status',['status','-s',a.session],25)
        elif phase=='status':
            if code or child['accelerator'] not in path.read_text(errors='replace').upper():raise RuntimeError('allocated hardware mismatch')
            self.launch(a,'upload',['upload','-s',a.session,str(a.payload),'/content/research-upload.tar.gz'],120)
        elif phase=='upload':
            if code:raise RuntimeError('runtime upload failed')
            if a.task['plan'].get('version') in (48,49,50,51):
                self.launch(a,'kernel',['exec','-s',a.session,'--timeout','30','-f',str(self.root/'scripts/check_colab_kernel.py')],45)
            else:self.launch(a,'install',['install','-s',a.session,'uv==0.13.1'],180)
        elif phase=='kernel':
            if code:raise RuntimeError('default kernel inspection failed before dependency changes')
            self.download(a,'kernel_download','/content/task-reference-kernel.json','kernel.json',30)
        elif phase=='kernel_download':
            if code:raise RuntimeError('default kernel inspection receipt unavailable')
            kernel=json.loads((self.root/'artifacts/colab'/a.session/'kernel.json').read_text())
            if kernel.get('supported') is not True or kernel.get('python',[])[:2] != [3,13]:
                raise RuntimeError('default Colab Python changed; update and verify project before installing dependencies')
            child['actual_default_python']=kernel['python'];self.budget.ledger.save()
            if a.task['plan'].get('version') in (49,50,51):
                self.launch(a,'bootstrap',['exec','-s',a.session,'--timeout','180','-f',str(self.root/'scripts/install_colab_bootstrap.py')],210)
            else:self.launch(a,'install',['install','-s',a.session,'uv==0.13.1'],180)
        elif phase=='bootstrap':
            if code:raise RuntimeError('bounded default-kernel bootstrap failed; no automatic retry')
            self.execute(a)
        elif phase=='install':
            if code:
                if connection_lost(path) and not a.install_retries:
                    a.install_retries+=1;self.launch(a,'install',['install','-s',a.session,'uv==0.13.1'],180);return
                raise RuntimeError('runtime bootstrap install failed')
            self.execute(a)
        elif phase=='exec':
            if code:
                child['exec_cli_failed']=True
                if a.task['plan'].get('version') in (48,49,50,51) and worker_not_started(self.root,a.session):
                    raise RuntimeError('candidate worker did not start; cleanup without retry')
                if a.task['plan'].get('version') not in (38,39,40,41,42,43,44,45,47,48,49,50,51) and not a.exec_retries and worker_not_started(self.root,a.session):
                    a.exec_retries+=1;self.execute(a,preserve_deadline=True);return
            a.phase='await_export';a.probe_due=0.;child['phase']=a.phase;self.budget.ledger.save();self.save()
        elif phase=='ready':
            if code:
                message=path.read_text(errors='replace')
                if 'HTTP 404' in message:a.probe_failures=0
                else:
                    a.probe_failures+=1
                    if any(status in message for status in ('HTTP 401','HTTP 403')) or a.probe_failures>=3:
                        raise RuntimeError('remote export status unavailable after bounded retries')
                a.phase='await_export';a.probe_due=time.monotonic()+10
            else:
                a.download_attempts=1;self.download(a,'download','/content/research-artifacts.tar.gz','artifacts.tar.gz')
        elif phase=='download':
            if code:
                if a.download_attempts>=3:raise RuntimeError('final download retries exhausted')
                a.download_attempts+=1;self.download(a,'download','/content/research-artifacts.tar.gz','artifacts.tar.gz');return
            if a.task['plan'].get('version') in (48,49,50,51):
                if a.task['plan']['version'] in (49,50,51):
                    from rl_stocks.runtime.colab.boosting_runtime import extract_transport as extract_screen_transport
                else:
                    from rl_stocks.runtime.colab.task_screen_artifacts import extract_screen_transport
                from rl_stocks.training.task_reference_runtime import checksum
                output=self.root/'artifacts/colab'/a.session;archive=output/'artifacts.tar.gz'
                completion=extract_screen_transport(archive,a.task['plan'],Path(a.task['dataset']).name,output/'retrieved')
                if completion['python'] != child.get('actual_default_python'):
                    raise RuntimeError('training interpreter differs from inspected default kernel')
                child['transport_verified']=True;child['training_verified']=False
                child['retrieved'].append(str(archive))
                self.state['completed'][a.task['id']]={'session':a.session,'root':str(output/'retrieved/artifacts'),
                    'archive_sha256':checksum(archive),'completion':completion,'runs':[],
                    'acceptance_stage':'transport-only; post-shutdown model/reference verification pending'}
                self.save();self.stop(a)
            elif a.task['plan'].get('version') in (43, 46, 47):
                a.phase='await_validation';child['phase']=a.phase;self.budget.ledger.save();self.save()
            else:
                output=self.root/'artifacts/colab'/a.session;archive=output/'artifacts.tar.gz'
                runs=validate_archive(archive,a.task['plan'],Path(a.task['dataset']).name)
                self.accept_verified_export(a,runs,archive,already_extracted=False)
        elif phase=='validate':
            if code:raise RuntimeError('full saved-artifact verification failed; inspect local validation output')
            output=self.root/'artifacts/colab'/a.session
            runs=json.loads((output/'verification.json').read_text())
            self.accept_verified_export(a,runs,output/'artifacts.tar.gz',already_extracted=True)
        elif phase=='salvage':
            name='salvage-checkpoint.tar.gz' if a.task['plan'].get('version') in (48,49,50,51) else 'checkpoint.tar.gz'
            if code==0:child['retrieved'].append(str(self.root/'artifacts/colab'/a.session/name))
            self.stop(a)
        elif phase=='stop':self.launch(a,'verify',['sessions'],25,teardown=True)
        elif phase=='verify':
            listing=path.read_text(errors='replace');endpoint=child.get('endpoint')
            valid=not code and ('No active sessions found' in listing or 'Hardware:' in listing)
            absent=valid and f'[{a.session}]' not in listing and (not endpoint or endpoint not in listing)
            # Without an endpoint, a listing containing other assignments cannot prove ownership absence.
            absent=absent and (bool(endpoint) or 'No active sessions found' in listing)
            if absent:
                self.budget.finish_child(a.session,True);a.phase='done';self.save()
            elif a.stop_attempts<3:self.stop(a)
            else:
                self.budget.finish_child(a.session,False);a.phase='done';self.save()
                raise RuntimeError('owned runtime cleanup not verified')

    def accept_verified_export(self,a,runs,archive,*,already_extracted):
        output=self.root/'artifacts/colab'/a.session
        if not already_extracted:
            with tarfile.open(archive) as tar:tar.extractall(output/'retrieved',filter='data')
        child=self.budget.active['children'][a.session]
        child['training_verified']=True;child['retrieved'].append(str(archive))
        self.state['completed'][a.task['id']]={'session':a.session,'root':str(output/'retrieved/artifacts'),
            'runs':[{k:r[k] for k in ('algorithm','seed','actual_steps','bundle_id')} for r in runs]}
        self.save();self.stop(a)

    def start_local_validation(self,a):
        task_screen = a.task['plan'].get('version') in (46, 47)
        duration = 1800 if task_screen else 300
        self.guard_study(duration + 360);self.budget.guard(a.session,duration + 360)
        a.phase='validate';a.sequence+=1
        folder=self.root/'artifacts/colab'/a.session
        module = 'verify_task_screen_export' if task_screen else 'verify_screen_export'
        args=['-m','rl_stocks.runtime.colab.' + module,'--archive',str(folder/'artifacts.tar.gz'),
              '--plan',str(self.root/'.runtime/payloads'/a.session/'job-plan.json'),
              '--dataset-id',Path(a.task['dataset']).name,'--output',str(folder/'verification.json'),
              '--retrieved',str(folder/'retrieved')]
        path=self.root/'.runtime'/a.session/f'validate-{a.sequence}-output.txt'
        if task_screen:
            from rl_stocks.runtime.colab.verify_task_screen_export import verification_environment
            a.command=Command([sys.executable],args,self.root,path,duration,
                              env=verification_environment(os.environ))
        else:
            a.command=Command([sys.executable],args,self.root,path,duration)
        self.budget.active['children'][a.session]['phase']=a.phase
        self.budget.ledger.save();self.save()

    def step(self,a):
        if a.phase in ('pending','done'):return
        if not self.fatal:self.snapshot(a)
        if a.phase=='await_validation':
            if any(other.phase=='validate' for other in self.actors):return
            self.start_local_validation(a);return
        if a.phase=='await_export':
            if time.monotonic()+20>=a.exec_deadline:raise TimeoutError('remote export deadline')
            if time.monotonic()>=a.probe_due:
                child=self.budget.active['children'][a.session]
                if a.task['plan'].get('version') not in (38,39,40,41,42,43,44,45,47,48,49,50,51) and child.get('exec_cli_failed') and not a.exec_retries and worker_not_started(self.root,a.session):
                    a.exec_retries+=1;self.execute(a,preserve_deadline=True);return
                self.download(a,'ready','/content/research-artifacts.ready','export.ready',20)
            return
        if a.command is None:return
        command=a.command;code=command.poll()
        lost=a.phase in ('exec','install') and connection_lost(command.path)
        if code is None and not lost and not command.expired():return
        if code is None:
            command.terminate()
            if not lost:
                if a.phase in ('stop','verify','salvage','ready','download'):code=1
                else:raise TimeoutError('runtime operation deadline: '+a.phase)
            else:code=1
        else:command.close()
        a.command=None;self.completed_command(a,code,command.path)

    def run(self):
        state_dir=self.root/'.runtime';state_dir.mkdir(exist_ok=True)
        with (state_dir/'allocation.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if self.state_path.exists():raise RuntimeError('existing fleet state requires recovery review')
            if self.budget.ledger.value['budget_stopped'] or any(a['status']!='stopped' for a in self.budget.ledger.value['attempts']):
                raise BudgetStop('project stop or unresolved ownership requires manual review')
            if any(t['plan'].get('version') in (21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,47,48,49,50,51) for t in self.tasks) and not self.budget.ledger.provider_limits and self.budget.ledger.account_teardown_balance<170:
                raise BudgetStop('study requires account floor150/teardown170')
            if not (self.root/'requirements.lock').is_file():raise RuntimeError('dependency lock missing')
            if any(t['plan'].get('version') == 44 for t in self.tasks) or any(not j['smoke'] for t in self.tasks for j in t['plan']['jobs']):
                git=repository_state(self.root)
                if git.get('dirty')!='' or not git.get('revision'):raise RuntimeError('clean committed research source required')
            self.cli.short(['version'])
            for cmd in ('usage','new','status','install','exec','upload','download','stop','sessions'):self.cli.short([cmd,'--help'])
            for a in self.actors:a.payload=prepare_payload(self.root,a.task['dataset'],a.task['plan'],a.session)
            usage=parse_usage(self.cli.short(['usage']))
            self.budget.start(self.name,usage,len(self.tasks),**({} if self.allocation_plan_seconds is None else {'allocation_plan_seconds':self.allocation_plan_seconds}))
            self.last_meter=time.monotonic();self.state['status']='running';self.save()
            previous={s:signal.signal(s,lambda *_:setattr(self,'interrupted',True)) for s in (signal.SIGINT,signal.SIGTERM)}
            cleanup_deadline=None
            try:
                while True:
                    if self.interrupted and not self.fatal:self.fail(KeyboardInterrupt())
                    if time.monotonic()-self.last_meter>=60:
                        try:self.meter()
                        except BaseException as error:self.fail(error)
                    active=[a for a in self.actors if a.phase not in ('pending','done')]
                    if self.fatal and cleanup_deadline is None:cleanup_deadline=time.monotonic()+360
                    if cleanup_deadline and time.monotonic()>cleanup_deadline:break
                    if not self.fatal:
                        try:
                            self.guard_study(60)
                            for a in active:
                                if a.phase not in ('stop','verify'):self.budget.guard(a.session,60)
                            pending=next((a for a in self.actors if a.phase=='pending'),None)
                            if pending and len(active)<self.concurrency and not any(a.phase in ('new','status') for a in active):
                                if pending.task['plan'].get('version') in (49,50,51):
                                    if pending.task['plan']['version'] in (50,51):
                                        from rl_stocks.runtime.colab.boosting_review import claim
                                    else:
                                        from rl_stocks.runtime.colab.boosting_runtime import claim
                                    claim(self.budget.ledger,pending.session,True) if pending.task['plan']['version']==51 else claim(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=7200,teardown_reserve_seconds=900)
                                elif pending.task['plan'].get('version') == 48:
                                    from rl_stocks.training.task_reference_runtime import claim_candidate
                                    claim_candidate(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=7200,teardown_reserve_seconds=600)
                                elif pending.task['plan'].get('version') == 47:
                                    from rl_stocks.training.task_execution import claim_screen
                                    claim_screen(self.budget.ledger, pending.session,
                                                 pending.task['plan']['task_screen']['task_role'])
                                    self.budget.admit(pending.session, 'CPU',
                                        allocation_seconds=pending.task['plan']['allocation_deadline_seconds'],
                                        teardown_reserve_seconds=360)
                                elif pending.task['plan'].get('version') == 45:
                                    from rl_stocks.training.task_runtime import claim_profile
                                    claim_profile(self.budget.ledger, pending.session)
                                    self.budget.admit(pending.session, 'CPU', allocation_seconds=7200,
                                                      teardown_reserve_seconds=360)
                                elif pending.task['plan'].get('version') == 44:
                                    from rl_stocks.training.task_runtime import claim_smoke
                                    claim_smoke(self.budget.ledger, pending.session,
                                                pending.task['plan']['task_smoke']['task_role'])
                                    self.budget.admit(pending.session, 'CPU', allocation_seconds=7200,
                                                      teardown_reserve_seconds=360)
                                elif pending.task['plan'].get('version')==43:
                                    from rl_stocks.training.recurrent_screen_runtime import claim_screen_cell
                                    arm=pending.task['plan']['comparison_screen']['arm']
                                    claim_screen_cell(self.budget.ledger,pending.session,arm)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=pending.task['plan']['allocation_deadline_seconds'],teardown_reserve_seconds=360)
                                elif pending.task['plan'].get('version')==42:
                                    from rl_stocks.training.recurrent_execution_review import claim_corrected_profile
                                    claim_corrected_profile(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=1200,teardown_reserve_seconds=420)
                                elif pending.task['plan'].get('version')==41:
                                    from rl_stocks.training.recurrent_comparison_runtime import claim_profile
                                    claim_profile(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=900,teardown_reserve_seconds=420)
                                elif pending.task['plan'].get('version')==40:
                                    from rl_stocks.training.recurrent_environment_runtime import claim_allocation
                                    claim_allocation(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=900,teardown_reserve_seconds=420)
                                elif pending.task['plan'].get('version')==39:
                                    from rl_stocks.training.recurrent_sac_smoke_runtime import claim_allocation
                                    claim_allocation(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=900,teardown_reserve_seconds=420)
                                elif pending.task['plan'].get('version')==38:
                                    from rl_stocks.training.sac_update_runtime import claim_allocation
                                    claim_allocation(self.budget.ledger,pending.session)
                                    self.budget.admit(pending.session,'CPU',allocation_seconds=900,teardown_reserve_seconds=420)
                                else:self.budget.admit(pending.session,pending.task['plan']['accelerator'])
                                pending.phase='admitted'
                                args=['new','-s',pending.session]
                                if pending.task['plan']['accelerator']!='CPU':args+=['--gpu',pending.task['plan']['accelerator']]
                                self.launch(pending,'new',args,180)
                        except BaseException as error:self.fail(error)
                    for a in self.actors:
                        if time.monotonic()-self.last_meter>=60:
                            try:self.meter()
                            except BaseException as error:self.fail(error)
                        try:self.step(a)
                        except BaseException as error:
                            if not self.fatal:self.state.update(failed_task=a.task['id'],failure_phase=a.phase)
                            self.fail(error)
                    if not any(a.phase not in ('pending','done') for a in self.actors):
                        if self.fatal or all(a.phase=='done' for a in self.actors):break
                    time.sleep(.5)
            except BaseException as error:
                self.fail(error)
                # Handled code-path failures still receive a bounded cleanup loop.
                deadline=time.monotonic()+360
                while any(a.phase not in ('pending','done') for a in self.actors) and time.monotonic()<deadline:
                    for a in self.actors:
                        try:self.step(a)
                        except BaseException:pass
                    time.sleep(.5)
            finally:
                for a in self.actors:
                    if a.command:a.command.terminate();a.command=None
                    if a.snapshot:a.snapshot.terminate();a.snapshot=None
                    if a.session in self.budget.active['children'] and a.phase!='done':self.budget.finish_child(a.session,False)
                try:self.meter()
                except BaseException:pass
                clean=self.budget.finish()
                self.state.update(status='complete' if clean and not self.fatal and len(self.state['completed'])==len(self.tasks) else 'failed',cleanup_verified=clean)
                self.save()
                for s,handler in previous.items():signal.signal(s,handler)
                summary={'fleet':self.name,'completed_cells':len(self.state['completed']),
                    'conservative_project_units':self.budget.ledger.value['consumed'],
                    'remaining_project_units':self.budget.ledger.remaining_project_units,'cleanup_verified':clean,
                    'budget_stopped':self.budget.ledger.value['budget_stopped'],
                    'metering_unreliable':self.budget.active.get('metering_unreliable',False)}
                print(json.dumps(summary),flush=True)
                for child in self.budget.active['children'].values():
                    if child['status']!='stopped':print('Cleanup failed. Session: '+child['session']+'. Recovery: '+
                        ' '.join(self.cli.command+['stop','-s',child['session']]),flush=True)
            if self.state['status']!='complete':raise RuntimeError('fleet failed; inspect private state and owned recovery IDs')
            return self.state


def recover(root,cli,fleet_name,state_path):
    """Concurrently stop recorded children; never allocate or clear budget stops."""
    root=Path(root);state_path=Path(state_path)
    with (root/'.runtime/allocation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        budget=FleetBudget(root/'.runtime/usage-ledger.json')
        state=json.loads(state_path.read_text())
        if (budget.active.get('kind')!='fleet' or budget.active['session']!=fleet_name or
                state.get('fleet')!=fleet_name):
            raise ValueError('exact recorded fleet and matching state file required')
        fleet=object.__new__(Fleet)
        fleet.root=root;fleet.cli=cli;fleet.budget=budget;fleet.state=state
        fleet.state_path=state_path;fleet.name=fleet_name;fleet.last_meter=0.
        fleet.fatal='Recovery';fleet.interrupted=False;fleet.actors=[]
        for name,child in budget.active['children'].items():
            task={'id':state.get('sessions',{}).get(name,{}).get('task',name)}
            fleet.actors.append(Runtime(task,name,phase='done' if child['status']=='stopped' else 'recover'))
        previous={s:signal.signal(s,signal.SIG_IGN) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            for actor in fleet.actors:
                if actor.phase!='done':fleet.stop(actor)
            deadline=time.monotonic()+360
            while any(a.phase!='done' for a in fleet.actors) and time.monotonic()<deadline:
                if time.monotonic()-fleet.last_meter>=60:
                    try:fleet.meter()
                    except Exception:pass
                for actor in fleet.actors:
                    try:fleet.step(actor)
                    except Exception:pass
                time.sleep(.5)
        finally:
            for actor in fleet.actors:
                if actor.command:actor.command.terminate()
                if actor.phase!='done':budget.finish_child(actor.session,False)
            try:fleet.meter()
            except BaseException:pass
            clean=budget.finish()
            state.update(cleanup_verified=clean,status='failed');fleet.save()
            for s,handler in previous.items():signal.signal(s,handler)
        print(json.dumps({'fleet':fleet_name,'cleanup_verified':clean}),flush=True)
        if not clean:
            for child in budget.active['children'].values():
                if child['status']!='stopped':print('Cleanup failed. Session: '+child['session']+'. Recovery: '+
                    ' '.join(cli.command+['stop','-s',child['session']]),flush=True)
            raise RuntimeError('fleet recovery cleanup incomplete; recorded owned IDs remain unresolved')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=Path)
    parser.add_argument('--recover',help='Cleanup an exact recorded fleet ID; never starts training')
    parser.add_argument('--concurrency',type=int,default=1)
    parser.add_argument('--cli-python',required=True)
    parser.add_argument('--state-output',type=Path,required=True)
    parser.add_argument('--study-unit-limit',type=float)
    parser.add_argument('--study-start-units',type=float)
    args=parser.parse_args();root=Path.cwd().resolve()
    cli=CLI(root,args.cli_python)
    if args.recover:
        if args.jobs:parser.error('--recover cannot combine --jobs')
        if args.study_unit_limit is not None or args.study_start_units is not None:parser.error('recovery does not accept study budget overrides')
        recover(root,cli,args.recover,args.state_output)
    else:
        if not args.jobs:parser.error('--jobs is required unless recovering')
        Fleet(root,cli,json.loads(args.jobs.read_text()),args.concurrency,args.state_output,
              study_limit=args.study_unit_limit,study_start=args.study_start_units).run()


if __name__=='__main__':main()
