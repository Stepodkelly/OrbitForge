export type CoordinatorRequest = {
  id: string; project_id: string; title: string; description: string;
  kind: 'direction'|'dataset'|'review'|'configuration'; required: boolean;
  stage_id: string; status: 'pending'|'resolved';
  options: {id:string;label:string;description:string}[];
  answer: {option_id:string;note:string}|null; created_at:string; resolved_at:string|null;
};
export type Project = {
  project_id:string; name:string; brief:string; spec:Record<string,unknown>|null;
  status:string;created_at:string;updated_at:string;latest_run_id:string|null;
  runs: Array<{run_id:string;project_id?:string;plan_id:string;spec:any;mode:string;status:string;created_at:string;updated_at:string;stages:any[];completed_stages:number;total_stages:number;last_event_seq:number;retry_of?:string|null;error:string|null;result_available:boolean}>;
  requests:CoordinatorRequest[];
};
