"use client";

import { useParams, useRouter } from "next/navigation";
import { Trash2 } from "lucide-react";
import { toast } from "sonner";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button, buttonVariants } from "@/components/ui/button";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { RunReportView } from "@/components/runs/run-report";
import { isActive, useDeleteRun, useRun } from "@/lib/queries";

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { data, isLoading, error, refetch } = useRun(id);
  const remove = useDeleteRun();

  const onDelete = () =>
    remove.mutate(id, {
      onSuccess: (r) => {
        toast.success("Run deleted", { description: `${r.deleted_objects} objects removed from reports/${id}/` });
        router.push("/runs");
      },
      onError: (e) => toast.error("Couldn't delete the run", { description: e.message }),
    });

  return (
    <div className="space-y-8">
      <div className="animate-fade-in flex flex-wrap items-start justify-between gap-4 border-b border-border pb-5">
        <div className="min-w-0">
          <h1 className="page-title font-mono text-xl break-all">{id}</h1>
          <p className="text-sm text-muted-foreground mt-1.5 capitalize">{data ? `${data.kind} run` : "Run report"}</p>
        </div>
        <AlertDialog>
          <AlertDialogTrigger asChild>
            <Button variant="outline" size="sm" disabled={!data || isActive(data.status) || remove.isPending}>
              <Trash2 aria-hidden className="h-3.5 w-3.5" />
              Delete run
            </Button>
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Delete this run?</AlertDialogTitle>
              <AlertDialogDescription>
                Every object under <span className="font-mono">reports/{id}/</span> (report, metrics, checkpoint) is
                deleted from B2. The dataset it read and other runs are not touched.
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction className={buttonVariants({ variant: "destructive" })} onClick={onDelete}>
                Delete
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      </div>
      {error ? (
        <ErrorState error={error} onRetry={() => refetch()} />
      ) : isLoading || !data ? (
        <Skeleton className="h-64 w-full" />
      ) : (
        <RunReportView report={data} />
      )}
    </div>
  );
}
